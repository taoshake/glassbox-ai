import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { spawnSync } from 'node:child_process';
import ts from 'typescript';

const restrictedPipes = process.platform === 'win32' &&
  spawnSync(process.execPath, ['--version'], { windowsHide: true }).error?.code === 'EPERM';

export default defineConfig({
  plugins: [restrictedPipes && {
    name: 'in-process-typescript',
    enforce: 'pre',
    transform(source, id) {
      if (!/\.[mc]?[tj]sx?$/.test(id)) return;
      if (id.includes('/node_modules/')) {
        if (source.includes('process.env.NODE_ENV')) return source.replaceAll('process.env.NODE_ENV', JSON.stringify(process.env.NODE_ENV ?? 'development'));
        return;
      }
      const result = ts.transpileModule(source, {fileName:id, compilerOptions:{
        jsx:ts.JsxEmit.ReactJSX, target:ts.ScriptTarget.ES2022, module:ts.ModuleKind.ESNext,
        sourceMap:true, inlineSources:true,
      }});
      return {code:result.outputText, map:result.sourceMapText};
    },
  }, !restrictedPipes && react(), tailwindcss()],
  ...(restrictedPipes ? {esbuild:false as const, resolve:{preserveSymlinks:true}, optimizeDeps:{noDiscovery:true,include:[]}, build:{target:'esnext',minify:false as const,cssMinify:'lightningcss' as const}} : {}),
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        ws: true,
      },
    },
  },
});
