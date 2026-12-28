// Build with tools/build_workflow_setup.py and the matching local workflow kit.
// Per-user extraction and verification. No elevation, network, registry or Fluent calls.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Windows.Forms;

[assembly: AssemblyTitle("Fluent Auto CFD Workflow Setup")]
[assembly: AssemblyDescription("Offline installer for the standalone Case workflow")]

internal static class Kit
{
    private const string Prefix = "FluentAutoCFD/";
    private const string Manifest = "SHA256SUMS.txt";
    internal static readonly string Version, Name, Checksum;
    private static readonly Assembly Program = Assembly.GetExecutingAssembly();
    private static readonly StringComparer IgnoreCase = StringComparer.OrdinalIgnoreCase;

    static Kit()
    {
        using (var reader = new StreamReader(Program.GetManifestResourceStream("Workflow.info"), Encoding.UTF8))
        {
            Version = reader.ReadLine();
            Name = "FluentAutoCFD-Workflow-" + Version + "-Windows-x64.zip";
            Checksum = reader.ReadLine();
        }
    }

    internal static string DefaultPath
    {
        get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                                   "FluentAutoCFD", "Workflow", Version); }
    }

    private static string Digest(Stream stream)
    {
        using (var sha = SHA256.Create())
            return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
    }

    private static string SafePath(string root, string relative)
    {
        var path = Path.GetFullPath(Path.Combine(root, relative));
        if (!path.StartsWith(root.TrimEnd('\\') + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("文件路径超出安装目录。");
        return path;
    }

    private static Dictionary<string, string> ReadManifest(ZipArchive kit)
    {
        var names = new HashSet<string>(IgnoreCase);
        var bad = new Regex(@"[\\:*?""<>|\x00-\x1f]|(^|/)(/|$)|[. ](/|$)|(^|/)(con|prn|aux|nul|com\d|lpt\d)(\.|/|$)",
                            RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
        long total = 0;
        foreach (var item in kit.Entries)
        {
            if (!item.FullName.StartsWith(Prefix, StringComparison.Ordinal))
                throw new InvalidDataException("存档的根目录不一致。");
            string name = item.FullName.Substring(Prefix.Length);
            if (bad.IsMatch(name) || !names.Add(name) || item.Length > 1024L * 1024 * 1024)
                throw new InvalidDataException("存档文件名或大小异常。" + name);
            total += item.Length;
            if (total > 1024L * 1024 * 1024 || names.Count > 20000)
                throw new InvalidDataException("文件包超出安装器支持的范围。");
        }
        foreach (var required in new[] { Manifest, "AutoCFD/AutoCFD.exe", "使用说明.html",
                                         "Skill/fluent-auto-cfd-" + Version + ".zip" })
            if (!names.Contains(required)) throw new InvalidDataException("缺少 " + required);
        var expected = new Dictionary<string, string>(StringComparer.Ordinal);
        var index = kit.GetEntry(Prefix + Manifest);
        using (var reader = new StreamReader(index.Open(), new UTF8Encoding(false, true)))
        {
            string line;
            while ((line = reader.ReadLine()) != null)
            {
                var match = Regex.Match(line, @"^([0-9a-f]{64})  (.+)$");
                string file = match.Groups[2].Value;
                if (!match.Success || IgnoreCase.Equals(file, Manifest) || !names.Contains(file))
                    throw new InvalidDataException("校验清单无效。");
                expected.Add(file, match.Groups[1].Value);
            }
        }
        using (var stream = index.Open()) expected.Add(Manifest, Digest(stream));
        if (names.Count != expected.Count) throw new InvalidDataException("文件数量与清单不一致。");
        foreach (var item in kit.Entries)
            if (!expected.ContainsKey(item.FullName.Substring(Prefix.Length)))
                throw new InvalidDataException("清单缺项。");
        return expected;
    }

    private static void NoLinks(string file)
    {
        if ((File.GetAttributes(file) & FileAttributes.ReparsePoint) != 0)
            throw new IOException("安装目录中存在链接。请选择新目录。");
    }

    private static void VerifyFiles(string root, Dictionary<string, string> expected, Action<int> progress)
    {
        int count = 0;
        var dirs = new Stack<string>();
        dirs.Push(root);
        while (dirs.Count > 0)
        {
            string dir = dirs.Pop();
            NoLinks(dir);
            foreach (string file in Directory.EnumerateFileSystemEntries(dir))
            {
                NoLinks(file);
                if (Directory.Exists(file)) { dirs.Push(file); continue; }
                string name = file.Substring(root.Length + 1).Replace('\\', '/');
                string hash;
                if (!expected.TryGetValue(name, out hash))
                    throw new IOException("目录中已有其他文件。请另选一个新目录。");
                using (var input = File.OpenRead(file))
                    if (hash != Digest(input)) throw new IOException("文件内容不一致，未覆盖。" + name);
                progress(++count);
            }
        }
        if (count != expected.Count) throw new IOException("目录中的文件不完整。请另选一个新目录。");
    }

    private static Stream OpenPackage()
    {
        var embedded = Program.GetManifestResourceStream("Workflow.zip");
        if (embedded != null) return embedded;
        string path = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, Name);
        if (!File.Exists(path)) throw new FileNotFoundException("请先完整解压总包，安装器与 Windows ZIP 须在同一目录。");
        return File.OpenRead(path);
    }

    internal static string Target(string path)
    {
        if (String.IsNullOrWhiteSpace(path) || !Regex.IsMatch(path, @"^[a-zA-Z]:[\\/]") ||
            path.Substring(2).Contains(":") || Regex.IsMatch(path, @"[. ]([\\/]|$)"))
            throw new ArgumentException("请选择本地磁盘上的完整目录路径。");
        string result = Path.GetFullPath(path).TrimEnd('\\');
        if (result.Length < 4 || File.Exists(result))
            throw new ArgumentException("请选择盘符下的新目录，避免使用磁盘根目录或已有文件。");
        return result;
    }

    // An existing destination is only checked. Publishing uses a sibling on the same volume.
    internal static string Execute(string path, bool verifyOnly, Action<int> update)
    {
        int last = -1;
        Action<int> progress = delegate(int p) { if (p != last) { last = p; update(p); } };
        progress(1);
        using (var package = OpenPackage())
        {
            if (Digest(package) != Checksum) throw new InvalidDataException("安装包校验失败。请取回同一版本的原始文件。");
            package.Position = 0;
            progress(8);
            using (var zip = new ZipArchive(package, ZipArchiveMode.Read))
            {
                var index = ReadManifest(zip);
                if (path == null)
                {
                    foreach (var item in zip.Entries)
                        using (var stream = item.Open())
                            if (Digest(stream) != index[item.FullName.Substring(Prefix.Length)])
                                throw new InvalidDataException("归档内容与清单不符。");
                    return "压缩包已核验，共 " + index.Count + " 个文件。";
                }
                string target = Target(path);
                bool exists = Directory.Exists(target);
                if (!exists && verifyOnly) throw new DirectoryNotFoundException("指定目录尚未安装。");
                if (exists)
                {
                    VerifyFiles(target, index, n => progress(8 + 92 * n / index.Count));
                    return "已通过校验，未改动已有文件。";
                }
                string parent = Directory.GetParent(target).FullName;
                string stage = SafePath(parent, ".wf-" + Guid.NewGuid().ToString("N").Substring(0, 12));
                if (Directory.Exists(stage)) throw new IOException("暂存目录冲突，请重试。");
                foreach (string name in index.Keys)
                {
                    if (SafePath(stage, name).Length >= 259 || SafePath(target, name).Length >= 259)
                        throw new PathTooLongException("目标路径过长。请选较短的目录。");
                }
                Directory.CreateDirectory(stage);
                int count = 0;
                foreach (var item in zip.Entries)
                {
                    string file = SafePath(stage, item.FullName.Substring(Prefix.Length));
                    Directory.CreateDirectory(Path.GetDirectoryName(file));
                    using (var output = new FileStream(file, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                    using (var input = item.Open()) input.CopyTo(output);
                    progress(8 + 57 * ++count / index.Count);
                }
                VerifyFiles(stage, index, n => progress(65 + 34 * n / index.Count));
                Directory.Move(stage, target);
                progress(100);
                return "已安装并核验 " + index.Count + " 个文件。";
            }
        }
    }
}

internal sealed class WorkflowSetup : Form
{
    private static readonly Color Navy = Color.FromArgb(19, 48, 66);
    private static readonly Color Teal = Color.FromArgb(0, 106, 94);
    private static readonly Color Gray = Color.FromArgb(76, 101, 116);
    private readonly TextBox folder;
    private readonly Button browse, action, cancel;
    private readonly Label status;
    private readonly ProgressBar bar;
    private bool busy, complete;

    private static Label Caption(Control form, string text, int x, int y, int w, int h, Color color, float size, bool bold)
    {
        var label = new Label { Text = text, Bounds = new Rectangle(x, y, w, h), ForeColor = color,
            BackColor = Color.Transparent, UseMnemonic = false,
            Font = new Font("Microsoft YaHei UI", size, bold ? FontStyle.Bold : FontStyle.Regular),
            TextAlign = ContentAlignment.MiddleLeft };
        form.Controls.Add(label);
        return label;
    }

    private Button AddButton(string text, int x, int y, int width, bool primary)
    {
        var button = new Button { Text = text, Bounds = new Rectangle(x, y, width, 36),
            Cursor = Cursors.Hand, FlatStyle = FlatStyle.Flat, BackColor = primary ? Teal : Color.White,
            ForeColor = primary ? Color.White : Navy, UseVisualStyleBackColor = false };
        button.FlatAppearance.BorderColor = primary ? Teal : Color.FromArgb(191, 207, 215);
        Controls.Add(button);
        return button;
    }

    private WorkflowSetup()
    {
        SuspendLayout();
        AutoScaleDimensions = new SizeF(96, 96);
        AutoScaleMode = AutoScaleMode.Dpi;
        Font = new Font("Microsoft YaHei UI", 10);
        ShowIcon = false;
        Text = "Fluent Auto CFD  ·  独立工作流安装";
        ClientSize = new Size(664, 438);
        BackColor = Color.White;
        FormBorderStyle = FormBorderStyle.FixedDialog;
        StartPosition = FormStartPosition.CenterScreen;
        MaximizeBox = false;
        var header = new Panel { BackColor = Navy, Bounds = new Rectangle(0, 0, 664, 110) };
        Controls.Add(header);
        Caption(header, "FLUENT AUTO CFD     /     WORKFLOW  " + Kit.Version, 28, 15, 590, 24,
                Color.FromArgb(139, 225, 201), 10, true);
        Caption(header, "安装独立工作流", 26, 40, 600, 55, Color.White, 21, true);
        Caption(this, "包含 Windows 命令行、中文使用说明和可选 Skill 安装包。", 28, 126, 608, 28, Navy, 11, true);
        Caption(this, "离线分析可直接使用。启动实际求解需要本机安装 Fluent 并具有有效许可。", 28, 155, 612, 27, Gray, 10, false);
        Caption(this, "安装目录", 28, 199, 250, 25, Navy, 10, true);
        folder = new TextBox { Bounds = new Rectangle(31, 233, 505, 30), Text = Kit.DefaultPath };
        Controls.Add(folder);
        browse = AddButton("选择…", 548, 228, 86, false);
        browse.Click += delegate {
            using (var dialog = new FolderBrowserDialog()) {
                dialog.Description = "选择上级目录。将在其中新建 FluentAutoCFD 的版本目录。";
                if (dialog.ShowDialog(this) == DialogResult.OK)
                    folder.Text = Path.Combine(dialog.SelectedPath, "FluentAutoCFD", "Workflow", Kit.Version);
            }
        };
        status = Caption(this, "已有安装会先校验，已有文件不会被覆盖。", 28, 274, 606, 46, Gray, 10, false);
        bar = new ProgressBar { Bounds = new Rectangle(31, 327, 603, 8), Style = ProgressBarStyle.Continuous };
        Controls.Add(bar);
        cancel = AddButton("关闭", 386, 368, 91, false);
        cancel.Click += delegate { Close(); };
        action = AddButton("开始安装", 488, 368, 146, true);
        action.Click += Run;
        AcceptButton = action;
        CancelButton = cancel;
        FormClosing += delegate(object sender, FormClosingEventArgs e) { if (busy) e.Cancel = true; };
        ResumeLayout(false);
        PerformLayout();
    }

    private async void Run(object sender, EventArgs args)
    {
        try
        {
            if (complete)
            {
                Process.Start(new ProcessStartInfo("explorer.exe", "\"" + folder.Text + "\"") {
                    UseShellExecute = false, FileName = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Windows), "explorer.exe")
                });
                return;
            }
            string path = Kit.Target(folder.Text);
            folder.Text = path;
            status.ForeColor = Teal;
            status.Text = "正在校验并准备工作流，请稍候…";
            busy = true;
            action.Enabled = cancel.Enabled = browse.Enabled = false;
            folder.ReadOnly = true;
            IProgress<int> progress = new Progress<int>(value => bar.Value = value);
            string result = await Task.Run(() => Kit.Execute(path, false, progress.Report));
            complete = true;
            bar.Value = 100;
            status.Text = result + "打开目录后，请先看「使用说明.html」。";
            action.Text = "打开安装目录";
        }
        catch (Exception error)
        {
            status.ForeColor = Color.FromArgb(153, 53, 34);
            status.Text = error.Message;
            bar.Value = 0;
        }
        finally
        {
            busy = false;
            cancel.Enabled = action.Enabled = true;
            folder.ReadOnly = complete;
            browse.Enabled = !complete;
        }
    }

    [STAThread]
    public static int Main(string[] args)
    {
        try
        {
            if (args.Length > 0)
            {
                string result;
                if (args.Length == 1 && args[0] == "--check-kit")
                    result = Kit.Execute(null, false, n => { });
                else if (args.Length == 2 && (args[0] == "--verify" || args[0] == "--install"))
                    result = Kit.Execute(args[1], args[0] == "--verify", n => { });
                else return 2;
                Console.WriteLine(result);
                return 0;
            }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            using (var dialog = new WorkflowSetup())
            {
#if PREVIEW
                using (var panel = new Panel { Size = dialog.ClientSize, BackColor = dialog.BackColor, Font = dialog.Font })
                using (var image = new Bitmap(panel.Width, panel.Height))
                {
                    while (dialog.Controls.Count > 0) panel.Controls.Add(dialog.Controls[0]);
                    panel.CreateControl();
                    panel.DrawToBitmap(image, new Rectangle(Point.Empty, panel.Size));
                    image.Save("workflow-setup-preview.png", System.Drawing.Imaging.ImageFormat.Png);
                }
#else
                Application.Run(dialog);
#endif
            }
            return 0;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error.Message);
            if (args.Length == 0) MessageBox.Show(error.Message, "Fluent Auto CFD");
            return 1;
        }
    }
}
