// Conjure.exe: the setup builds this on each computer (with the C# compiler that comes with Windows) so Conjure
// opens with a double-click and no console window. It starts the program's window with the program's own Python,
// or the setup when that is not there yet.
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

static class ConjureLauncher
{
    [STAThread]
    static int Main()
    {
        string here = AppDomain.CurrentDomain.BaseDirectory;
        string pyw = Path.Combine(here, @"venv\Scripts\pythonw.exe");
        string gui = Path.Combine(here, "comfy_judge_gui.py");
        string settings = Path.Combine(here, "comfy_judge_settings.py");
        string setup = Path.Combine(here, "Setup.bat");
        try
        {
            ProcessStartInfo p;
            if (File.Exists(pyw) && File.Exists(gui) && File.Exists(settings))
            {
                p = new ProcessStartInfo(pyw, "\"" + gui + "\"");
                p.UseShellExecute = false;
            }
            else if (File.Exists(setup))
            {
                p = new ProcessStartInfo(setup);      // not set up yet (or the setup was undone): run it
                p.UseShellExecute = true;
            }
            else
            {
                MessageBox.Show("Conjure's files were not found next to Conjure.exe (" + here + ").", "Conjure",
                                MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }
            p.WorkingDirectory = here;
            Process.Start(p);
            return 0;
        }
        catch (Exception e)
        {
            MessageBox.Show("Could not start Conjure: " + e.Message, "Conjure", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
