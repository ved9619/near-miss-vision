import { useEffect, useState, type FormEvent } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

type Run = {
  id: string;
  name: string;
  created: string;
  status: string;
  engine: string;
  metrics?: {
    source: string;
    frames: number;
    candidates: number;
    median_tracking_ms: number;
    p95_tracking_ms: number;
    fps_total: number;
  };
};
type State = { busy: boolean; coreml: boolean; runs: Run[] };
const engines: Record<string, string> = {
  yolo: "YOLOX · CPU",
  coreml: "YOLOX · Core ML",
  tensorflow: "TensorFlow · SSD",
};
function Studio() {
  const [state, set] = useState<State>();
  const [error, fail] = useState("");
  const [offline, disconnected] = useState(false);
  const [pending, sending] = useState(false);
  const [engine, choose] = useState("yolo");
  const [file, select] = useState<File>();
  const [selected, show] = useState("");
  async function refresh() {
    try {
      const r = await fetch("/api/runs");
      if (!r.ok) throw Error();
      set(await r.json());
      disconnected(false);
    } catch {
      disconnected(true);
    }
  }
  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 3000);
    return () => clearInterval(timer);
  }, []);
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const data = new FormData(e.currentTarget);
    if (!file) data.delete("video");
    sending(true);
    fail("");
    try {
      const r = await fetch("/api/runs", { method: "POST", body: data });
      const payload = await r.json();
      if (!r.ok)
        throw Error(
          typeof payload.detail === "string"
            ? payload.detail
            : "Check the video and thresholds.",
        );
      show(payload.id);
      await refresh();
    } catch (err) {
      fail(String(err));
    } finally {
      sending(false);
    }
  }
  const run = state?.runs.find((r) => r.id === selected) ?? state?.runs[0];
  const base = "/reports/" + run?.id + "/";
  const m = run?.metrics;
  return (
    <>
      <header>
        <strong>◫ &nbsp; NEAR-MISS VISION</strong>
        <span>
          {offline ? "Disconnected" : state ? "● Local studio" : "Connecting…"}
        </span>
      </header>
      <main>
        <h1>Traffic analysis</h1>
        <div className="layout">
          <form onSubmit={submit}>
            <h2>New analysis</h2>
            <label className="file">
              {file?.name ?? "Choose a traffic video"}
              <input
                name="video"
                type="file"
                accept="video/mp4"
                onChange={(e) => select(e.target.files?.[0])}
              />
            </label>
            <p>
              {file ? (
                <button
                  type="button"
                  onClick={() => {
                    select(undefined);
                    const el =
                      document.querySelector<HTMLInputElement>(
                        "input[type=file]",
                      );
                    if (el) el.value = "";
                  }}
                >
                  Use A40 sample
                </button>
              ) : (
                "Leave empty to try the 10 s A40 sample. MP4 up to 100 MiB."
              )}
            </p>
            <label>
              Detector
              <select
                name="engine"
                value={engine}
                onChange={(e) => choose(e.target.value)}
              >
                {Object.keys(engines)
                  .filter((k) => k !== "coreml" || state?.coreml)
                  .map((k) => (
                    <option key={k} value={k}>
                      {engines[k]}
                    </option>
                  ))}
              </select>
            </label>
            <p>
              {engine === "tensorflow"
                ? "Position-based tracking"
                : "ByteTrack · Kalman motion model"}
            </p>
            <div className="inputs">
              <label>
                Gap (px)
                <input
                  name="gap"
                  type="number"
                  defaultValue="18"
                  min="1"
                  max="500"
                  required
                />
              </label>
              <label>
                Lookahead (s)
                <input
                  name="horizon"
                  type="number"
                  step=".1"
                  defaultValue=".8"
                  min=".1"
                  max="5"
                  required
                />
              </label>
            </div>
            <label>
              Confidence
              <input
                key={engine}
                name="confidence"
                type="number"
                defaultValue={engine === "tensorflow" ? ".66" : ".30"}
                min=".1"
                max=".89"
                step=".01"
                required
              />
            </label>
            <label>
              <input type="checkbox" name="flow" /> Optical flow measurements
            </label>
            <label>
              <input type="checkbox" name="lanes" /> Highlight possible lane
              markings
            </label>
            <button
              className="primary"
              disabled={pending || !state || state.busy || offline}
            >
              {pending
                ? "Submitting…"
                : state?.busy
                  ? "Processing…"
                  : "Run analysis →"}
            </button>
            <p role="alert">{error}</p>
          </form>
          <section>
            <article>
              <h2>{run?.name ?? "Review workspace"}</h2>
              {m ? (
                <>
                  <video
                    key={base}
                    controls
                    playsInline
                    src={base + "review.mp4"}
                    preload="metadata"
                  />
                  <div className="metrics">
                    {[
                      ["Candidates", m.candidates],
                      ["Frames", m.frames],
                      ["Median", m.median_tracking_ms.toFixed(1) + " ms"],
                      ["P95", m.p95_tracking_ms.toFixed(1) + " ms"],
                    ].map(([title, val]) => (
                      <div key={title}>
                        {title}
                        <b>{val}</b>
                      </div>
                    ))}
                  </div>
                  <p>{m.source} · Detection and tracking time per frame</p>
                  <nav>
                    <a className="primary" href={base + "index.html"}>
                      Review encounters ↗
                    </a>
                    <a href={base + "events.csv"} download>
                      Events CSV
                    </a>
                    <a href={base + "tracks.csv"} download>
                      Tracks CSV
                    </a>
                  </nav>
                </>
              ) : (
                <div className="empty">
                  {!run
                    ? "Run the sample or choose a recording to see annotated video and ranked encounters."
                    : run.status === "running"
                      ? "Processing frames and preparing clips…"
                      : "Analysis " +
                        run.status +
                        ". Check the input and the local analysis.log."}
                </div>
              )}
            </article>
            <article>
              <h2>Recent runs</h2>
              {!state?.runs.length && <p>No recordings analysed yet.</p>}
              {state?.runs.map((r) => (
                <button
                  className="row"
                  key={r.id}
                  aria-pressed={run?.id === r.id}
                  onClick={() => show(r.id)}
                >
                  <span>
                    {r.name}
                    <small>{new Date(r.created).toLocaleString()}</small>
                  </span>
                  <span>{engines[r.engine]}</span>
                  <span>
                    {r.metrics ? r.metrics.candidates + " flagged" : r.status}
                  </span>
                </button>
              ))}
            </article>
          </section>
        </div>
        <p>
          Review candidates manually. Camera perspective can make separate
          vehicles appear close together.
        </p>
        <p>
          A40 sample · Kathinka Engels / Sounds of Changes ·{" "}
          <a href="https://commons.wikimedia.org/wiki/File:Motorway_A40_-_on_bridge_above_the_traffic.webm">
            Source
          </a>{" "}
          · <a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>{" "}
          · Cropped, trimmed and muted
        </p>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<Studio />);
