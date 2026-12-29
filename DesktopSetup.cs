using System;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Windows.Forms;

internal static class DesktopSetup
{
    [STAThread]
    private static int Main(string[] args)
    {
        try
        {
            bool test = args.Length == 2 && args[0] == "--extract-test";
            string target = test ? Path.GetFullPath(args[1]) : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "YADAK Document Lab");
            Directory.CreateDirectory(target);
            using (var payload = Assembly.GetExecutingAssembly().GetManifestResourceStream("payload.zip"))
            using (var zip = new ZipArchive(payload, ZipArchiveMode.Read))
            {
                foreach (var entry in zip.Entries)
                {
                    string path = Path.GetFullPath(Path.Combine(target, entry.FullName));
                    if (!path.StartsWith(target.TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)) throw new IOException("Invalid package entry.");
                    Directory.CreateDirectory(Path.GetDirectoryName(path));
                    using (var input = entry.Open()) using (var output = File.Create(path)) input.CopyTo(output);
                }
            }
            if (!test)
            {
                string executable = Path.Combine(target, "YADAK-DocumentLab.exe");
                string programs = Environment.GetFolderPath(Environment.SpecialFolder.Programs);
                var shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
                foreach (string directory in new[] { Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), programs })
                {
                    string shortcutPath = Path.Combine(directory, "YADAK Document Lab.lnk");
                    object shortcut = shell.GetType().InvokeMember("CreateShortcut", BindingFlags.InvokeMethod, null, shell, new object[] { shortcutPath });
                    shortcut.GetType().InvokeMember("TargetPath", BindingFlags.SetProperty, null, shortcut, new object[] { executable });
                    shortcut.GetType().InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, shortcut, new object[] { target });
                    shortcut.GetType().InvokeMember("Save", BindingFlags.InvokeMethod, null, shortcut, null);
                }
                System.Diagnostics.Process.Start(executable);
            }
            return 0;
        }
        catch (Exception error) { MessageBox.Show(error.Message, "YADAK Setup"); return 1; }
    }
}
