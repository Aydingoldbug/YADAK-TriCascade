using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Windows.Forms;

internal sealed class DesktopApp : Form
{
    private readonly PictureBox before = new PictureBox(), after = new PictureBox();
    private readonly Label status = new Label(), sourceLabel = new Label();
    private readonly Button select = new Button(), run = new Button(), folder = new Button(), save = new Button();
    private readonly ComboBox routes = new ComboBox();
    private readonly ProgressBar progress = new ProgressBar();
    private string source, result;
    private Process worker;
    private readonly string python = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "runtime", "python.exe");
    private readonly string[] routeKeys = { "fold_mesh_case", "auto", "page_boundary_case", "boundary_mesh_case", "curved_case", "screen_document_case", "screen_axis_case", "full_frame_case", "cascade" };

    [STAThread]
    private static void Main(string[] args)
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new DesktopApp(args.Length > 0 ? args[0] : null));
    }

    private DesktopApp(string initial)
    {
#if SPEED
        Text = "YADAK | آزمایشگاه اصلاح سند - شش‌وجهی V3 Speed";
#else
        Text = "YADAK | آزمایشگاه اصلاح سند - شش‌وجهی V3";
#endif
        MinimumSize = new Size(900, 600);
        Size = new Size(1300, 850);
        StartPosition = FormStartPosition.CenterScreen;
        Font = new Font("Segoe UI", 10);
        BackColor = Color.FromArgb(238, 242, 247);
        var layout = new TableLayoutPanel { Dock = DockStyle.Fill, RowCount = 4, ColumnCount = 1, Padding = new Padding(12) };
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 55));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 38));
        layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 64));
        Controls.Add(layout);
        var toolbar = new FlowLayoutPanel { Dock = DockStyle.Fill, FlowDirection = FlowDirection.RightToLeft, WrapContents = false };
        ConfigureButton(select, "انتخاب عکس", 130);
        ConfigureButton(run, "اصلاح تصویر", 130);
        ConfigureButton(folder, "پوشه نتیجه", 120);
        ConfigureButton(save, "ذخیره تصویر", 125);
        routes.DropDownStyle = ComboBoxStyle.DropDownList;
        routes.Width = 210;
        routes.Items.AddRange(new object[] { "شبکه شش‌وجهی (آزمایشی)", "خودکار", "مرز کاغذ", "سند خمیده", "نمای گوشی - چرخش", "نمای گوشی - اعوجاج", "سند تمام قاب", "کالیبراسیون متریک" });
        routes.SelectedIndex = 0;
        toolbar.Controls.AddRange(new Control[] { select, run, routes, folder, save });
        layout.Controls.Add(toolbar, 0, 0);
        sourceLabel.Dock = DockStyle.Fill; sourceLabel.TextAlign = ContentAlignment.MiddleRight; sourceLabel.AutoEllipsis = true;
        sourceLabel.Text = "یک تصویر JPG، PNG یا WebP انتخاب کنید.";
        layout.Controls.Add(sourceLabel, 0, 1);
        var panes = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 2, RowCount = 1 };
        panes.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50)); panes.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        panes.Controls.Add(Pane("خروجی اصلاح‌شده", after), 0, 0);
        panes.Controls.Add(Pane("تصویر اصلی", before), 1, 0);
        layout.Controls.Add(panes, 0, 2);
        var footer = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 1, RowCount = 2 };
        footer.RowStyles.Add(new RowStyle(SizeType.Percent, 70)); footer.RowStyles.Add(new RowStyle(SizeType.Percent, 30));
        status.Dock = DockStyle.Fill; status.TextAlign = ContentAlignment.MiddleRight; status.Text = "نسخه آزمایشی آفلاین؛ تأیید دیداری به معنی کالیبراسیون متریک نیست.";
        progress.Dock = DockStyle.Fill; progress.Visible = false; progress.Style = ProgressBarStyle.Marquee;
        footer.Controls.Add(status, 0, 0); footer.Controls.Add(progress, 0, 1); layout.Controls.Add(footer, 0, 3);
        run.Enabled = folder.Enabled = save.Enabled = false;
        select.Click += delegate { using (var dialog = new OpenFileDialog { Filter = "تصاویر|*.jpg;*.jpeg;*.png;*.webp;*.bmp;*.tif;*.tiff|همه فایل‌ها|*.*" }) { if (dialog.ShowDialog() == DialogResult.OK) LoadSource(dialog.FileName); } };
        run.Click += delegate { StartProcessing(); };
        folder.Click += delegate { if (result != null) Process.Start("explorer.exe", Quote(result)); };
        save.Click += delegate { if (result == null) return; string state = File.ReadAllText(Path.Combine(result, "status.txt")).Trim(); string suffix = state == "DIAGNOSTIC_ONLY" || state == "UNPROCESSABLE" ? "_diagnostic.png" : "_corrected.png"; using (var dialog = new SaveFileDialog { Filter = "PNG|*.png", FileName = Path.GetFileNameWithoutExtension(source) + suffix }) { if (dialog.ShowDialog() == DialogResult.OK) { if (String.Equals(Path.GetFullPath(source), Path.GetFullPath(dialog.FileName), StringComparison.OrdinalIgnoreCase)) { MessageBox.Show("فایل اصلی باید حفظ شود."); return; } File.Copy(Path.Combine(result, "preview.png"), dialog.FileName, true); } } };
        FormClosing += delegate(object sender, FormClosingEventArgs args) { if (worker != null && !worker.HasExited) { args.Cancel = true; MessageBox.Show("پردازش در جریان است؛ صبر کنید تا پایان یابد."); } };
        if (!String.IsNullOrEmpty(initial) && File.Exists(initial)) LoadSource(initial);
    }

    private static string Quote(string value) { return "\"" + value + "\""; }
    private static void ConfigureButton(Button button, string text, int width) { button.Text = text; button.Width = width; button.Height = 42; }
    private static Control Pane(string title, PictureBox picture)
    {
        var group = new GroupBox { Text = title, Dock = DockStyle.Fill, Padding = new Padding(8), RightToLeft = RightToLeft.Yes };
        picture.Dock = DockStyle.Fill; picture.SizeMode = PictureBoxSizeMode.Zoom; picture.BackColor = Color.White;
        group.Controls.Add(picture); return group;
    }
    private static void Display(PictureBox picture, string path)
    {
        if (picture.Image != null) { picture.Image.Dispose(); picture.Image = null; }
        if (path == null) return;
        using (var stream = File.OpenRead(path))
        using (var bitmap = Image.FromStream(stream)) picture.Image = new Bitmap(bitmap);
    }
    private void LoadSource(string file)
    {
        source = file; result = null; sourceLabel.Text = file; Display(after, null);
        try { Display(before, file); } catch { Display(before, null); }
        run.Enabled = true; folder.Enabled = save.Enabled = false; status.Text = "آماده پردازش";
    }
    private void StartProcessing()
    {
        if (!File.Exists(python)) { MessageBox.Show("محیط Python و OCR محلی پیدا نشد: " + python); return; }
        string module = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "desktop_process.py");
        result = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "YADAK Document Lab", DateTime.Now.ToString("yyyyMMdd_HHmmss_fff") + "_" + Guid.NewGuid().ToString("N").Substring(0, 6));
        Directory.CreateDirectory(Path.GetDirectoryName(result));
        select.Enabled = run.Enabled = routes.Enabled = folder.Enabled = save.Enabled = false; progress.Visible = true;
        status.Text = "در حال پردازش آفلاین...";
        worker = new Process();
        worker.StartInfo = new ProcessStartInfo(python, Quote(module) + " " + Quote(source) + " " + Quote(result) + " --route " + routeKeys[routes.SelectedIndex]) { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true, WorkingDirectory = AppDomain.CurrentDomain.BaseDirectory };
        worker.EnableRaisingEvents = true;
        worker.OutputDataReceived += delegate(object sender, DataReceivedEventArgs args) { if (args.Data != null && !IsDisposed) BeginInvoke((Action)(delegate { status.Text = args.Data; })); };
        worker.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs args) { };
        worker.Exited += delegate { if (!IsDisposed) BeginInvoke((Action)FinishProcessing); };
        try { worker.Start(); worker.BeginOutputReadLine(); worker.BeginErrorReadLine(); }
        catch (Exception error) { status.Text = error.Message; select.Enabled = run.Enabled = routes.Enabled = true; progress.Visible = false; }
    }
    private void FinishProcessing()
    {
        progress.Visible = false; select.Enabled = run.Enabled = routes.Enabled = true;
        string flag = Path.Combine(result, "status.txt");
        string preview = Path.Combine(result, "preview.png");
        if (!File.Exists(flag) || !File.Exists(preview)) { status.Text = "خطا در پردازش؛ پوشه نتیجه را بررسی کنید."; folder.Enabled = Directory.Exists(result); return; }
        Display(before, Path.Combine(result, "original_preview.png")); Display(after, preview);
        string value = File.ReadAllText(flag).Trim();
        save.Enabled = true; folder.Enabled = true;
        status.Text = (value == "DIAGNOSTIC_ONLY" || value == "UNPROCESSABLE") ? "فقط تشخیصی؛ مناسب چاپ تأیید نشده است — " + value : "نتیجه آزمایشی: " + value + " | گزارش در پوشه نتیجه";
    }
}
