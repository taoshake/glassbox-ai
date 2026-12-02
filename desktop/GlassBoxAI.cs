using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

[assembly: System.Reflection.AssemblyTitle("GlassBox AI")]
[assembly: System.Reflection.AssemblyProduct("GlassBox AI")]
[assembly: System.Reflection.AssemblyDescription("大模型底层原理可视化学习工作台")]
[assembly: System.Reflection.AssemblyVersion("1.0.0.0")]

namespace GlassBoxDesktop {
    internal static class Program {
        [STAThread]
        private static void Main() {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            string root = AppDomain.CurrentDomain.BaseDirectory;
            string key;
            using (var sha = SHA256.Create()) {
                byte[] bytes = Encoding.UTF8.GetBytes(Path.GetFullPath(Application.ExecutablePath).ToUpperInvariant());
                key = BitConverter.ToString(sha.ComputeHash(bytes), 0, 8).Replace("-", "");
            }
            try {
                using (var activate = new EventWaitHandle(false, EventResetMode.AutoReset, @"Local\GlassBoxAI.Activate." + key))
                using (var mutex = new Mutex(false, @"Local\GlassBoxAI.Instance." + key)) {
                    bool acquired;
                    try { acquired = mutex.WaitOne(0); } catch (AbandonedMutexException) { acquired = true; }
                    if (!acquired) { activate.Set(); return; }
                    try {
                        string state = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "GlassBoxAI", "Desktop", key);
                        Directory.CreateDirectory(state);
                        using (var window = new DesktopWindow(root, state, activate)) Application.Run(window);
                    } finally { mutex.ReleaseMutex(); }
                }
            } catch (Exception ex) {
                MessageBox.Show("无法打开 GlassBox AI。请完整解压应用目录，再运行 GlassBoxAI.exe。\n\n" + ex.Message,
                    "GlassBox AI", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }
    }

    internal sealed class DesktopWindow : Form {
        private readonly string root, stateDirectory, logFile, instanceFile;
        private readonly object logLock = new object();
        private readonly Panel messagePanel;
        private readonly Label status;
        private readonly Button openBrowser;
        private readonly System.Windows.Forms.Timer activateTimer;
        private readonly TaskCompletionSource<int> serverReady = new TaskCompletionSource<int>();
        private ChildJob job;
        private Process service;
        private WebView2 webView;
        private string address;
        private volatile bool closing;

        internal DesktopWindow(string root, string state, EventWaitHandle activate) {
            this.root = root;
            stateDirectory = state;
            logFile = Path.Combine(state, "desktop.log");
            instanceFile = Path.Combine(state, "instance.json");
            File.WriteAllText(logFile, DateTime.Now.ToString("s") + " Starting GlassBox AI\r\n");
            if (File.Exists(instanceFile)) File.Delete(instanceFile);

            Text = "GlassBox AI";
            Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            StartPosition = FormStartPosition.CenterScreen;
            var screen = Screen.PrimaryScreen.WorkingArea;
            Size = new Size(Math.Min(1360, screen.Width), Math.Min(890, screen.Height));
            MinimumSize = new Size(560, 400);
            AutoScaleMode = AutoScaleMode.Dpi;
            Font = new Font("Microsoft YaHei UI", 10);
            BackColor = Color.FromArgb(248, 247, 244);

            messagePanel = new Panel { Dock = DockStyle.Fill, Padding = new Padding(30) };
            var title = new Label { Dock = DockStyle.Top, Height = 55, Text = "GlassBox AI",
                Font = new Font("Segoe UI", 22, FontStyle.Bold), ForeColor = Color.FromArgb(60, 48, 120) };
            status = new Label { Dock = DockStyle.Fill, Text = "正在加载本地计算引擎…", AutoEllipsis = true };
            var actions = new FlowLayoutPanel { Dock = DockStyle.Bottom, Height = 46 };
            openBrowser = new Button { Text = "在默认浏览器打开", AutoSize = true, Visible = false };
            openBrowser.Click += delegate { OpenExternally(); };
            var logs = new Button { Text = "查看启动日志", AutoSize = true };
            logs.Click += delegate { Process.Start("notepad.exe", "\"" + logFile + "\""); };
            var exit = new Button { Text = "退出应用", AutoSize = true };
            exit.Click += delegate { Close(); };
            actions.Controls.AddRange(new Control[] { openBrowser, logs, exit });
            messagePanel.Controls.Add(status);
            messagePanel.Controls.Add(actions);
            messagePanel.Controls.Add(title);
            Controls.Add(messagePanel);
            activateTimer = new System.Windows.Forms.Timer { Interval = 200 };
            activateTimer.Tick += delegate {
                if (!activate.WaitOne(0)) return;
                if (WindowState == FormWindowState.Minimized) WindowState = FormWindowState.Normal;
                Show(); Activate(); BringToFront();
            };
            activateTimer.Start();
            Shown += async delegate { await StartApplication(); };
        }

        private void Log(string text) {
            if (String.IsNullOrEmpty(text)) return;
            try { lock (logLock) File.AppendAllText(logFile, text + Environment.NewLine); }
            catch (IOException) { /* A failed diagnostic write must not terminate the service. */ }
        }

        private void OpenExternally() {
            try { Process.Start(new ProcessStartInfo(address) { UseShellExecute = true }); }
            catch (Exception ex) { status.Text = "请在浏览器中打开 " + address + "\n" + ex.Message; }
        }

        private async Task StartApplication() {
            try {
                StartService();
                Task completed = await Task.WhenAny(serverReady.Task, Task.Delay(TimeSpan.FromMinutes(3)));
                if (closing) return;
                if (completed != serverReady.Task) throw new TimeoutException("计算引擎在三分钟内未就绪。");
                int port = await serverReady.Task;
                address = "http://127.0.0.1:" + port + "/";
                File.WriteAllText(instanceFile, "{\"port\":" + port + ",\"launcher_pid\":" +
                    Process.GetCurrentProcess().Id + ",\"backend_pid\":" + service.Id + "}");
                Log("Local service ready: " + address);
            } catch (Exception ex) {
                if (!closing) {
                    StopService();
                    Log(ex.ToString());
                    status.Text = "本地计算引擎启动失败。请确认已完整解压，且已安装 Microsoft Visual C++ x64 运行库。\n\n" +
                        ex.Message + "\n\n启动日志：" + logFile;
                }
                return;
            }
            try {
                status.Text = "计算引擎已就绪，正在打开学习工作台…";
                CoreWebView2Environment.SetLoaderDllFolderPath(Path.Combine(root, "webview2"));
                var environment = await CoreWebView2Environment.CreateAsync(null, Path.Combine(stateDirectory, "WebView"), null);
                if (closing) return;
                webView = new WebView2 { Dock = DockStyle.Fill, DefaultBackgroundColor = BackColor };
                Controls.Add(webView);
                webView.SendToBack();
                await webView.EnsureCoreWebView2Async(environment);
                if (closing) return;
                webView.CoreWebView2.Settings.IsStatusBarEnabled = false;
                webView.Source = new Uri(address);
                webView.BringToFront();
                webView.Focus();
            } catch (Exception ex) {
                if (closing) return;
                Log(ex.ToString());
                messagePanel.BringToFront();
                status.Text = "内嵌窗口未能打开。可在默认浏览器继续使用，或安装 Microsoft Edge WebView2 Runtime 后重新启动。\n\n" +
                    address + "\n\n使用浏览器时请保留此窗口。退出应用会关闭本次本地服务。";
                openBrowser.Visible = true;
            }
        }

        private void StartService() {
            string python = Path.Combine(root, "runtime", "python.exe");
            string server = Path.Combine(root, "desktop", "server.py");
            if (!File.Exists(python) || !File.Exists(server))
                throw new FileNotFoundException("缺少内置解释器或 desktop/server.py。");
            var start = new ProcessStartInfo(python, "-I -B -X utf8 \"" + server + "\"") {
                WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
                RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
            };
            service = new Process { StartInfo = start, EnableRaisingEvents = true };
            service.OutputDataReceived += delegate(object sender, DataReceivedEventArgs e) {
                const string ready = "GLASSBOX_READY ";
                int port;
                if (e.Data != null && e.Data.StartsWith(ready, StringComparison.Ordinal) &&
                    Int32.TryParse(e.Data.Substring(ready.Length), out port) && port > 0 && port <= 65535)
                    serverReady.TrySetResult(port);
                else Log(e.Data);
            };
            service.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs e) { Log(e.Data); };
            service.Exited += delegate {
                serverReady.TrySetException(new Exception("内置 Python 服务已退出，请查看启动日志。"));
                if (closing || !IsHandleCreated) return;
                try { BeginInvoke(new Action(delegate {
                    if (closing || address == null) return;
                    messagePanel.BringToFront();
                    openBrowser.Visible = false;
                    status.Text = "本次计算服务已退出，请查看日志，再重新打开应用。";
                })); } catch (InvalidOperationException) { /* Window closed while posting. */ }
            };
            job = new ChildJob();
            service.Start();
            job.Attach(service);
            service.BeginOutputReadLine();
            service.BeginErrorReadLine();
        }

        private void StopService() {
            if (service != null) {
                try {
                    if (!service.HasExited) {
                        service.StandardInput.WriteLine("stop");
                        service.StandardInput.Close();
                        if (!service.WaitForExit(1500)) service.Kill();
                    }
                } catch (InvalidOperationException) { }
                catch (IOException) { }
                catch (System.ComponentModel.Win32Exception ex) { Log(ex.Message); }
            }
            if (job != null) { job.Dispose(); job = null; }
        }

        protected override void OnFormClosing(FormClosingEventArgs e) {
            base.OnFormClosing(e);
            if (e.Cancel) return;
            closing = true;
            activateTimer.Stop();
            if (webView != null) { webView.Dispose(); webView = null; }
            StopService();
            if (service != null) service.Dispose();
            activateTimer.Dispose();
            try { File.Delete(instanceFile); } catch (IOException ex) { Log(ex.Message); }
        }
    }
}
