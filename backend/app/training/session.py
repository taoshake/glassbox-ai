import math
from threading import RLock, Thread
from time import perf_counter
from uuid import uuid4

import torch

from ..tracer.backward_tracer import inputs, model_lock
from ..tracer.vault import TensorVault
from .corpus import CORPORA


def get_lr(lr, step, total):
    return lr*(0.1 + 0.45*(1+math.cos(math.pi*step/total)))


class TrainingSession:
    def __init__(self, state, config):
        self.config, self.state = config, state
        if config.custom_text is None and config.corpus_id not in CORPORA:
            raise ValueError('找不到指定的训练语料')
        text = config.custom_text or CORPORA[config.corpus_id][1]
        self.corpus_label = '自定义语料' if config.custom_text is not None else CORPORA[config.corpus_id][0]
        self.model_id = config.model_id or state.models.load(
            config.preset,
            device=config.device,
            name=f'{config.preset} · 训练（{self.corpus_label}）',
            vault=state.parameters,
        )['model_id']
        self.model = state.models.get(self.model_id)
        if config.snapshot_layer >= len(self.model.model.layers) or config.seq_len+1 > self.model.config.max_position_embeddings:
            raise ValueError('快照层或训练序列长度越界')
        ids = state.tokenizer.encode(text)
        if len(ids) < 2 or max(ids) >= self.model.config.vocab_size:
            raise ValueError('语料至少需要两个模型词表内的词元')
        self.ids = torch.tensor(ids, device=self.model.device)
        _, self.prompt = inputs(state, self.model, config.sample_prompt)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.session_id = f'train_{uuid4().hex}'
        self.status = 'paused'
        self.error = None
        self.generation = 0
        self.lock = RLock()
        self.history, self.saved = [], {}

    @torch.no_grad()
    def snapshot(self, step, ids):
        index = self.config.snapshot_layer
        layer = self.model.model.layers[index]
        attention = layer.self_attn
        owner = f'snap_{uuid4().hex}'
        vault, refs = TensorVault(), {}

        def save(name, tensor, axes, role):
            key = vault.add(f'{owner}:{name}', tensor, name, axes, role)
            refs[name] = vault.meta(key, include_stats=False)

        for name, weight in layer.named_parameters():
            if weight.ndim == 2:
                save(f'model.layers.{index}.{name}', weight, ['row', 'column'], 'parameter')
        flash = attention.flash
        try:
            attention.flash = False
            def capture(_, args, output):
                save('attention', output[0], ['head', 'query', 'key'], 'probs')
            with attention.attn_dropout.register_forward_hook(capture):
                self.model(ids[:1])
        finally:
            attention.flash = flash
        summary = dict(step=step, snapshot_id=owner, layer_idx=index, tensors=refs)
        self.saved[step] = summary, vault
        self.state.publish_vault(owner, vault)

    def snapshot_at(self, step):
        with self.lock:
            summary, vault = self.saved[step]
            self.state.publish_vault(summary['snapshot_id'], vault)
            return summary

    def advance(self):
        cfg, model = self.config, self.model
        step = len(self.history)+1
        started = perf_counter()
        offsets = torch.randint(self.ids.numel(), (cfg.batch_size, 1), device=model.device)
        batch = self.ids[(offsets + torch.arange(cfg.seq_len+1, device=model.device)) % self.ids.numel()]
        rate = get_lr(cfg.lr, step, cfg.total_steps)
        self.optimizer.param_groups[0]['lr'] = rate
        with model_lock(self.state, self.model_id):
            mode = model.training
            try:
                model.train()
                self.optimizer.zero_grad(set_to_none=True)
                output = model(batch, labels=batch)
                loss = output.loss + output.aux_loss
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True).item()
                self.state.parameters.freeze_parameter_snapshots(f'{self.model_id}:')
                self.optimizer.step()
                self.state.models.record_update(self.model_id, corpus_name=self.corpus_label)
                self.state.parameters.invalidate_parameters(f'{self.model_id}:')
                model.eval()
                with torch.no_grad():
                    sample = self.prompt
                    for _ in range(4):
                        context = sample[:, -model.config.max_position_embeddings:]
                        token = model(context, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
                        sample = torch.cat((sample, token), dim=1)
                    sample_text = self.state.tokenizer.decode(sample[0].tolist())
                    saved = step % cfg.snapshot_interval == 0 or step == cfg.total_steps
                    if saved:
                        self.snapshot(step, batch)
            finally:
                model.train(mode)
        self.history.append(dict(step=step, loss=loss.item(), lr=rate, grad_norm=norm,
                                 tokens_per_sec=cfg.batch_size*cfg.seq_len/(perf_counter()-started),
                                 sample_text=sample_text, snapshot_saved=saved))
        if step == cfg.total_steps:
            self.status = 'completed'

    def summary(self):
        with self.lock:
            return dict(session_id=self.session_id, model_id=self.model_id, device=str(self.model.device),
                        status=self.status, error=self.error, config=self.config.model_dump(),
                        latest=self.history[-1] if self.history else None,
                        snapshots=[summary for summary, _ in self.saved.values()],
                        **{key: [row[field] for row in self.history] for key, field in
                           [('steps', 'step'), ('losses', 'loss'), ('lrs', 'lr'), ('grad_norms', 'grad_norm'), ('samples', 'sample_text')]})

    def manual(self, count):
        with self.lock:
            if self.status != 'paused':
                raise ValueError('仅可对暂停的会话执行单步训练')
            for _ in range(min(count, self.config.total_steps-len(self.history))):
                self.advance()
            return self.summary()

    def run(self, generation):
        while True:
            with self.lock:
                if self.generation != generation or self.status != 'running':
                    return
                try:
                    self.advance()
                except Exception as exc:
                    self.status, self.error = 'failed', f'训练中断：{exc}'
                    return

    def control(self, action):
        with self.lock:
            if action in {'pause', 'stop'} and self.status in {'completed', 'stopped'}:
                return self.summary()
            if self.status in {'completed', 'stopped', 'failed'}:
                raise ValueError('会话已经结束')
            self.generation += 1
            self.status = {'pause': 'paused', 'stop': 'stopped', 'start': 'running'}[action]
            if action == 'start':
                Thread(target=self.run, args=(self.generation,), daemon=True).start()
            return self.summary()
