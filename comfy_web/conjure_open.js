// Conjure: opens a result's workflow in ComfyUI when Conjure's Workflow button sends the browser here with
// ?conjure_open=<file>. Conjure adds this folder to ComfyUI in memory when it starts ComfyUI; no ComfyUI file changes.
import { app } from "../../scripts/app.js";

app.registerExtension({
  name: "Conjure.OpenWorkflow",
  setup() {
    this.open();          // not awaited: ComfyUI finishes starting while this waits
  },
  async open() {
    const url = new URL(window.location.href);
    const file = url.searchParams.get("conjure_open");
    if (!file || !/^[\w.-]+\.json$/.test(file)) return;
    url.searchParams.delete("conjure_open");
    window.history.replaceState(null, "", url.href);
    // ComfyUI brings back the workflows that were open last time just after this runs: wait until the one in front
    // has stayed the same for a moment (at most 15 s), so this workflow opens last and stays in front
    const store = () => app.extensionManager && app.extensionManager.workflow;
    let last = null, same = 0;
    for (let i = 0; i < 60 && same < 6; i++) {
      await new Promise((ok) => setTimeout(ok, 250));
      const w = store() && store().activeWorkflow;
      const now = w ? w.path || w.filename : null;
      same = now && now === last ? same + 1 : 0;
      last = now;
    }
    try {
      const r = await fetch("/extensions/conjure/open/" + encodeURIComponent(file) + "?t=" + Date.now());
      if (!r.ok) throw new Error("HTTP " + r.status);
      const wf = await r.json();
      const name = file.replace(/\.json$/, "");
      if (wf && wf.nodes && wf.links) await app.loadGraphData(wf, true, true, name);
      else await app.loadApiJson(wf, name);
    } catch (e) {
      console.error("[Conjure] could not open the workflow " + file, e);
      alert("Conjure could not open the workflow " + file + ": " + e);
    }
  },
});
