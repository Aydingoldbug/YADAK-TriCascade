using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Threading;
using System.Windows.Forms;

internal static class DesktopSetup6F
{
#if SPEED
    private const string ProductName = "YADAK Document Lab 6F V3 Speed";
    private const string ResourceName = "payload-6f-speed.zip";
#else
    private const string ProductName = "YADAK Document Lab 6F V3";
    private const string ResourceName = "payload-6f.zip";
#endif

    private static string LongPath(string path)
    {
        return path.Length < 240 || path.StartsWith(@"\\?\") ? path : @"\\?\" + path;
    }

    private static void Extract(string target, Action<int, int> progress)
    {
        target = Path.GetFullPath(target);
        string root = target.TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
        using (Stream payload = Assembly.GetExecutingAssembly().GetManifestResourceStream(ResourceName))
        {
            if (payload == null) throw new IOException("Package resource is missing: " + ResourceName);
            Directory.CreateDirectory(LongPath(target));
            using (var archive = new ZipArchive(payload, ZipArchiveMode.Read))
            {
                int total = archive.Entries.Count;
                int done = 0;
                int step = Math.Max(1, total / 200);
                foreach (var entry in archive.Entries)
                {
                    string path = Path.GetFullPath(Path.Combine(target, entry.FullName));
                    if (!path.StartsWith(root, StringComparison.OrdinalIgnoreCase)) throw new IOException("Invalid package entry.");
                    if (entry.FullName.EndsWith("/")) Directory.CreateDirectory(LongPath(path));
                    else
                    {
                        Directory.CreateDirectory(LongPath(Path.GetDirectoryName(path)));
                        using (Stream input = entry.Open())
                        using (var output = File.Create(LongPath(path))) input.CopyTo(output);
                    }
                    done++;
                    if (progress != null && (done % step == 0 || done == total)) progress(done, total);
                }
            }
        }
    }

    private static void CreateShortcut(object shell, string shortcutPath, string executable, string workingDirectory, string iconPath)
    {
        object shortcut = shell.GetType().InvokeMember("CreateShortcut", BindingFlags.InvokeMethod, null, shell, new object[] { shortcutPath });
        shortcut.GetType().InvokeMember("TargetPath", BindingFlags.SetProperty, null, shortcut, new object[] { executable });
        shortcut.GetType().InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, shortcut, new object[] { workingDirectory });
        if (!string.IsNullOrEmpty(iconPath) && File.Exists(iconPath))
            shortcut.GetType().InvokeMember("IconLocation", BindingFlags.SetProperty, null, shortcut, new object[] { iconPath + ",0" });
        shortcut.GetType().InvokeMember("Save", BindingFlags.InvokeMethod, null, shortcut, null);
    }

    private static string Quote(string value) { return "\"" + value + "\""; }

    private static void InstallShortcuts(string target, string executable)
    {
        string desktopShortcut = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), ProductName + ".lnk");
        string programsShortcut = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), ProductName + ".lnk");
        string uninstallShortcut = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), "Uninstall " + ProductName + ".lnk");
        string uninstall = Path.Combine(target, "Uninstall.cmd");
        string script = "@echo off\r\n" +
                        "taskkill /f /im YADAK-DocumentLab.exe >nul 2>&1\r\n" +
                        "del /f /q " + Quote(desktopShortcut) + " >nul 2>&1\r\n" +
                        "del /f /q " + Quote(programsShortcut) + " >nul 2>&1\r\n" +
                        "del /f /q " + Quote(uninstallShortcut) + " >nul 2>&1\r\n" +
                        "start \"\" /min powershell -NoProfile -ExecutionPolicy Bypass -Command \"Start-Sleep -Seconds 2; Remove-Item -LiteralPath '" + target.Replace("'", "''") + "' -Recurse -Force\"\r\n";
        File.WriteAllText(uninstall, script, System.Text.Encoding.Default);
        string icon = Path.Combine(target, "YADAK.ico");
        var shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        CreateShortcut(shell, desktopShortcut, executable, target, icon);
        CreateShortcut(shell, programsShortcut, executable, target, icon);
        CreateShortcut(shell, uninstallShortcut, uninstall, target, icon);
    }

    private sealed class SetupWindow : Form
    {
        private readonly string target;
        private readonly Label status = new Label();
        private readonly ProgressBar bar = new ProgressBar();
        private bool finished;
        public Exception Error { get; private set; }

        public SetupWindow(string target)
        {
            this.target = target;
            Text = "نصب " + ProductName;
            Font = new Font("Segoe UI", 10);
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            MinimizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            TopMost = true;
            ClientSize = new Size(520, 150);
            var title = new Label { Text = ProductName, Font = new Font("Segoe UI", 12, FontStyle.Bold), AutoSize = true, Location = new Point(18, 16) };
            status.Text = "آماده نصب...";
            status.AutoSize = false;
            status.Location = new Point(18, 54);
            status.Size = new Size(484, 24);
            status.AutoEllipsis = true;
            bar.Location = new Point(18, 86);
            bar.Size = new Size(484, 24);
            bar.Minimum = 0;
            bar.Maximum = 100;
            bar.Style = ProgressBarStyle.Continuous;
            Controls.Add(title);
            Controls.Add(status);
            Controls.Add(bar);
            Shown += delegate { new Thread(Work) { IsBackground = true }.Start(); };
            FormClosing += delegate(object sender, FormClosingEventArgs args) { if (!finished) args.Cancel = true; };
        }

        private void Work()
        {
            try
            {
                Extract(target, delegate(int done, int total)
                {
                    if (IsDisposed) return;
                    int percent = (int)Math.Min(100, done * 100L / Math.Max(1, total));
                    string text = "در حال نصب فایل‌ها... " + percent + "٪ (" + done + " از " + total + ")";
                    try { BeginInvoke((Action)delegate { if (!IsDisposed) { bar.Value = percent; status.Text = text; } }); } catch (InvalidOperationException) { }
                });
                if (IsDisposed) return;
                BeginInvoke((Action)Finish);
            }
            catch (Exception error)
            {
                Error = error;
                if (!IsDisposed)
                {
                    try { BeginInvoke((Action)delegate { finished = true; Close(); }); } catch (InvalidOperationException) { }
                }
            }
        }

        private void Finish()
        {
            try
            {
                string executable = Path.Combine(target, "YADAK-DocumentLab.exe");
                InstallShortcuts(target, executable);
                Process.Start(executable);
                finished = true;
                Close();
            }
            catch (Exception error)
            {
                Error = error;
                finished = true;
                Close();
            }
        }
    }

    [STAThread]
    private static int Main(string[] args)
    {
        AppContext.SetSwitch("Switch.System.IO.UseLegacyPathHandling", false);
        AppContext.SetSwitch("Switch.System.IO.BlockLongPaths", false);
        bool test = args.Length == 2 && args[0] == "--extract-test";
        string target = test ? Path.GetFullPath(args[1]) : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), ProductName);
        if (test)
        {
            try { Extract(target, null); return 0; }
            catch (Exception error)
            {
                try { File.WriteAllText(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "setup-error.txt"), error.ToString()); } catch { }
                return 1;
            }
        }
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Exception failure = null;
        using (var window = new SetupWindow(target))
        {
            Application.Run(window);
            failure = window.Error;
        }
        if (failure != null)
        {
            MessageBox.Show("نصب ناموفق بود.\n" + failure.Message, ProductName + " Setup");
            return 1;
        }
        return 0;
    }
}
