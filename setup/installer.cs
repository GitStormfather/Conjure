// ConjureSetup.exe: the one file a new user downloads. It carries Conjure's program files (a zip built into it by
// setup/build_installer.py), unpacks them into a folder the user picks, and starts the setup, which finds or installs
// Python, ComfyUI and LM Studio. Built with the C# compiler that comes with Windows (.NET Framework 4), C# 5 only.
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Windows.Forms;

static class ConjureInstaller
{
    const string Sizes =
        "Disk space, roughly (only what this computer does not have yet is downloaded, and only after you say yes):\r\n" +
        "  Conjure itself ..................................... under 5 MB\r\n" +
        "  Python 3.12, if no Python 3.10-3.13 is found ....... about 0.1 GB\r\n" +
        "  Conjure's Python libraries ......................... about 0.3 GB\r\n" +
        "  Sound judging for videos (optional) ................ about 4 GB\r\n" +
        "  ComfyUI Portable, if you have no ComfyUI ........... about 8 GB\r\n" +
        "  LM Studio, if you have none ........................ about 1.5 GB\r\n" +
        "  Judge and builder models (suggested for your card) . about 2-40 GB\r\n" +
        "  ffmpeg, if you have none ........................... about 0.2 GB\r\n" +
        "  A first picture model, if ComfyUI has none ......... about 5-25 GB\r\n" +
        "  Starting from nothing, in all: usually 25-60 GB.";

    static TextBox folder;
    static Label free;

    [STAThread]
    static int Main(string[] args)
    {
        if (args.Length == 2 && args[0].ToLowerInvariant() == "/extract")
            return Install(null, args[1], false) ? 0 : 1;   // only unpack the files (for scripts and tests)
        Application.EnableVisualStyles();
        Form f = new Form();
        f.Text = "Install Conjure";
        f.ClientSize = new Size(640, 470);
        f.FormBorderStyle = FormBorderStyle.FixedDialog;
        f.MaximizeBox = false;
        f.StartPosition = FormStartPosition.CenterScreen;
        f.BackColor = Color.FromArgb(11, 11, 12);
        f.ForeColor = Color.FromArgb(236, 236, 236);
        f.Font = new Font("Segoe UI", 9.5f);
        try { f.Icon = Icon.ExtractAssociatedIcon(Assembly.GetExecutingAssembly().Location); } catch (Exception) { }

        Label title = new Label();
        title.Text = "Conjure";
        title.Font = new Font("Segoe UI", 16f, FontStyle.Bold);
        title.SetBounds(20, 14, 600, 34);
        f.Controls.Add(title);

        Label intro = new Label();
        intro.Text = "Conjure makes pictures and videos from your description with ComfyUI, and a model in LM Studio " +
                     "judges each result and improves it. This puts Conjure's files in a folder, then opens its setup, " +
                     "which finds what you already have and offers to install the rest.";
        intro.ForeColor = Color.FromArgb(160, 160, 166);
        intro.SetBounds(20, 52, 600, 56);
        f.Controls.Add(intro);

        Label sizes = new Label();
        sizes.Text = Sizes;
        sizes.Font = new Font("Consolas", 9f);
        sizes.SetBounds(20, 112, 600, 200);
        f.Controls.Add(sizes);

        Label where = new Label();
        where.Text = "Install Conjure into:";
        where.SetBounds(20, 322, 600, 22);
        f.Controls.Add(where);

        folder = new TextBox();
        folder.Text = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Conjure");
        folder.SetBounds(20, 346, 500, 26);
        folder.BackColor = Color.FromArgb(38, 38, 42);
        folder.ForeColor = Color.FromArgb(236, 236, 236);
        folder.BorderStyle = BorderStyle.FixedSingle;
        folder.TextChanged += delegate { ShowFree(); };
        f.Controls.Add(folder);

        Button browse = MakeButton("Browse...", false);
        browse.SetBounds(528, 344, 92, 30);
        browse.Click += delegate
        {
            FolderBrowserDialog d = new FolderBrowserDialog();
            d.Description = "Pick the folder for Conjure (a 'Conjure' folder is made in it)";
            if (d.ShowDialog(f) == DialogResult.OK)
                folder.Text = Path.Combine(d.SelectedPath, "Conjure");
        };
        f.Controls.Add(browse);

        free = new Label();
        free.ForeColor = Color.FromArgb(160, 160, 166);
        free.SetBounds(20, 378, 600, 22);
        f.Controls.Add(free);
        ShowFree();

        Button install = MakeButton("Install and open the setup", true);
        install.SetBounds(400, 418, 220, 34);
        install.Click += delegate
        {
            if (Install(f, folder.Text.Trim(), true))
                f.Close();
        };
        f.Controls.Add(install);
        f.AcceptButton = install;

        Button cancel = MakeButton("Cancel", false);
        cancel.SetBounds(300, 418, 92, 34);
        cancel.Click += delegate { f.Close(); };
        f.Controls.Add(cancel);

        Application.Run(f);
        return 0;
    }

    static Button MakeButton(string text, bool primary)
    {
        Button b = new Button();
        b.Text = text;
        b.FlatStyle = FlatStyle.Flat;
        b.FlatAppearance.BorderSize = 0;
        b.BackColor = primary ? Color.White : Color.FromArgb(38, 38, 42);
        b.ForeColor = primary ? Color.FromArgb(17, 17, 17) : Color.FromArgb(236, 236, 236);
        if (primary) b.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);
        return b;
    }

    static void ShowFree()
    {
        try
        {
            string root = Path.GetPathRoot(Path.GetFullPath(folder.Text.Trim()));
            DriveInfo d = new DriveInfo(root);
            free.Text = string.Format("{0} has {1:0} GB free. Models can go on other drives: the setup asks where.",
                                      root.TrimEnd('\\'), d.AvailableFreeSpace / 1073741824.0);
        }
        catch (Exception)
        {
            free.Text = "";
        }
    }

    static bool Install(Form owner, string target, bool openSetup)
    {
        if (target.Length == 0)
            return false;
        try
        {
            target = Path.GetFullPath(target).TrimEnd('\\') + "\\";
            Directory.CreateDirectory(target);
            Stream zip = Assembly.GetExecutingAssembly().GetManifestResourceStream("conjure.zip");
            if (zip == null)
                throw new Exception("this installer does not carry Conjure's files (it was built without them)");
            int n = 0;
            using (ZipArchive a = new ZipArchive(zip, ZipArchiveMode.Read))
            {
                foreach (ZipArchiveEntry e in a.Entries)
                {
                    string dest = Path.GetFullPath(Path.Combine(target, e.FullName.Replace('/', '\\')));
                    if (!dest.StartsWith(target, StringComparison.OrdinalIgnoreCase))
                        continue;                                 // never write outside the folder
                    if (e.FullName.EndsWith("/"))
                    {
                        Directory.CreateDirectory(dest);
                        continue;
                    }
                    Directory.CreateDirectory(Path.GetDirectoryName(dest));
                    e.ExtractToFile(dest, true);                  // program files are replaced; your settings and runs are not in here
                    n++;
                }
            }
            if (!openSetup)
                return true;
            string setup = Path.Combine(target, "Setup.bat");
            ProcessStartInfo p = new ProcessStartInfo(setup);
            p.WorkingDirectory = target;
            p.UseShellExecute = true;
            Process.Start(p);
            return true;
        }
        catch (Exception e)
        {
            if (owner == null)
            {
                Console.Error.WriteLine(e.Message);
                return false;
            }
            MessageBox.Show(owner, "Could not install Conjure into " + target + ":\r\n\r\n" + e.Message, "Install Conjure",
                            MessageBoxButtons.OK, MessageBoxIcon.Error);
            return false;
        }
    }
}
