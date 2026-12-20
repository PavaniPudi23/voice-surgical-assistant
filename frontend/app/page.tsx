"use client";

import { ChangeEvent, FormEvent, useEffect, useRef, useState } from "react";

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api";
type Summary = { report_name: string; clinician_summary: string; patient_summary: string; chunks_indexed: number; note: string };
type Turn = { question: string; answer: string; sources: string[] };
type SpeechRecognitionLike = {
  lang: string; interimResults: boolean; onresult: ((event: any) => void) | null;
  onerror: (() => void) | null; onend: (() => void) | null; start: () => void; stop: () => void;
};
type SpeechWindow = Window & { SpeechRecognition?: new () => SpeechRecognitionLike; webkitSpeechRecognition?: new () => SpeechRecognitionLike };

export default function Home() {
  const [summary, setSummary] = useState<Summary | null>(null);
  const [tab, setTab] = useState<"clinician" | "patient">("clinician");
  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("Connecting to local assistant…");
  const [provider, setProvider] = useState("local");
  const [error, setError] = useState("");
  const [listening, setListening] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const chatEnd = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetch(`${API}/health`).then(async r => { if (!r.ok) throw new Error(); const h = await r.json(); setProvider(h.provider); setStatus(h.provider === "ollama-cloud" ? (h.cloud_key_configured ? `Ollama Cloud ready · ${h.chat_model}` : "Ollama Cloud selected · API key missing") : `Local AI ready · ${h.chat_model} · ${h.active_report || "no report loaded"}`); })
      .catch(() => setStatus("Backend unavailable · start the local API to continue"));
  }, []);
  useEffect(() => { chatEnd.current?.scrollIntoView({ behavior: "smooth" }); }, [turns]);

  async function upload(file?: File) {
    if (!file) return;
    setBusy(true); setError(""); setSummary(null); setTurns([]);
    const data = new FormData(); data.append("file", file);
    try {
      const response = await fetch(`${API}/reports`, { method: "POST", body: data });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Upload failed");
      setSummary(payload); setStatus(`${provider === "ollama-cloud" ? "Cloud report ready" : "Report ready"} · ${payload.chunks_indexed} sections indexed`);
    } catch (e) { setError(e instanceof Error ? e.message : "Could not process report"); }
    finally { setBusy(false); if (fileInput.current) fileInput.current.value = ""; }
  }

  async function ask(text = question) {
    const clean = text.trim(); if (!clean || busy) return;
    setBusy(true); setError(""); setQuestion("");
    try {
      const response = await fetch(`${API}/ask`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: clean }) });
      const payload = await response.json(); if (!response.ok) throw new Error(payload.detail || "Question failed");
      setTurns(previous => [...previous, { question: clean, answer: payload.answer, sources: payload.sources }]);
    } catch (e) { setError(e instanceof Error ? e.message : "Could not answer that question"); }
    finally { setBusy(false); }
  }

  function listen() {
    const w = window as SpeechWindow; const Recognition = w.SpeechRecognition || w.webkitSpeechRecognition;
    if (!Recognition) { setError("Voice input is not available in this browser. Try Chrome or Edge, or type your question."); return; }
    const recognition = new Recognition(); recognition.lang = "en-US"; recognition.interimResults = false;
    recognition.onresult = event => { const spoken = event.results[0][0].transcript; setQuestion(spoken); setListening(false); };
    recognition.onerror = () => { setListening(false); setError("I could not hear that clearly. Please try again or type your question."); };
    recognition.onend = () => setListening(false); setListening(true); recognition.start();
  }

  function speak(text: string) {
    if (!("speechSynthesis" in window)) { setError("Audio playback is not supported in this browser."); return; }
    window.speechSynthesis.cancel(); const utterance = new SpeechSynthesisUtterance(text); utterance.rate = 0.96; window.speechSynthesis.speak(utterance);
  }

  function submitQuestion(event: FormEvent) { event.preventDefault(); void ask(); }
  function onFileChange(event: ChangeEvent<HTMLInputElement>) { void upload(event.target.files?.[0]); }
  function clearReport() {
    void fetch(`${API}/reports`, { method: "DELETE" }).then(() => { setSummary(null); setTurns([]); setError(""); setStatus("Local AI ready · no report loaded"); });
  }

  return <main className="shell">
    <header className="topbar">
      <a className="brand" href="#top"><span className="brand-mark">V</span><span>vox<span className="brand-light">surge</span><small>PRE-OPERATIVE ASSISTANT</small></span></a>
      <div className="top-status"><i className={status.startsWith("Local AI ready") || status.startsWith("Report ready") ? "online" : "offline"} />{status}</div>
      <div className="secure"><span>⌑</span> LOCAL SESSION</div>
    </header>

    <section className="hero" id="top">
      <div className="eyebrow"><span className="pulse" /> SURGICAL PREPARATION · INFORMATION SUPPORT</div>
      <h1>Clarity before<br /><em>the procedure.</em></h1>
      <p>Review reports, surface key details, and ask questions hands-free.<br className="desktop" /> Choose local AI or connect Ollama Cloud.</p>
    </section>

    <section className="workspace">
      <aside className="left-column">
        <div className="section-heading"><div><span className="step">01</span><h2>Patient report</h2></div>{summary && <button className="text-button" onClick={clearReport}>Clear report</button>}</div>
        {!summary ? <button className={`dropzone ${busy ? "loading" : ""}`} onClick={() => fileInput.current?.click()} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); void upload(e.dataTransfer.files?.[0]); }} disabled={busy}>
          <input ref={fileInput} type="file" accept=".pdf,.txt,application/pdf,text/plain" onChange={onFileChange} hidden />
          <span className="upload-icon">↑</span><strong>{busy ? "Reading report and preparing summaries…" : "Add a report"}</strong><span>Drop a PDF or text file here, or browse</span><small>PDF or TXT · up to 20 MB</small>
        </button> : <div className="report-card"><div className="file-icon">▤</div><div className="report-info"><strong>{summary.report_name}</strong><span>{summary.chunks_indexed} report sections ready for questions</span></div><span className="ready-tag">READY</span></div>}
        {error && <div className="error-box">{error}</div>}
        <div className="privacy-note"><span>◈</span><div><strong>{provider === "ollama-cloud" ? "Ollama Cloud processing" : "Local processing"}</strong><p>{provider === "ollama-cloud" ? "Report text and selected question context are sent to Ollama Cloud. Use fictional demo reports only." : "AI inference and document search run on your machine. This prototype is for demonstration and must not be used to make clinical decisions."}</p></div></div>
        <div className="workflow-card"><div className="workflow-title">HOW IT WORKS <span>4 STEPS</span></div><div className="workflow-step"><b>1</b><div><strong>Upload a report</strong><small>PDF text extraction</small></div></div><div className="workflow-step"><b>2</b><div><strong>Review two summaries</strong><small>Clinician and patient views</small></div></div><div className="workflow-step"><b>3</b><div><strong>Ask a question</strong><small>Search grounded in the report</small></div></div><div className="workflow-step"><b>4</b><div><strong>Verify the source</strong><small>Check the original document</small></div></div></div>
      </aside>

      <section className="right-column">
        <div className="section-heading"><div><span className="step">02</span><h2>Report review</h2></div>{summary && <span className="generated">AI SUMMARY</span>}</div>
        {!summary ? <div className="empty-panel"><div className="empty-orbit"><span>✳</span></div><strong>Your report review will appear here</strong><p>Upload a report to create clear summaries and enable document-based questions.</p></div> : <>
          <div className="summary-panel">
            <div className="tab-row"><button className={tab === "clinician" ? "active" : ""} onClick={() => setTab("clinician")}>Clinician view</button><button className={tab === "patient" ? "active" : ""} onClick={() => setTab("patient")}>Patient view</button><button className="listen-button" onClick={() => speak(tab === "clinician" ? summary.clinician_summary : summary.patient_summary)}>▶ Listen</button></div>
            <div className="summary-content"><div className="summary-kicker">{tab === "clinician" ? "CLINICAL SUMMARY" : "PLAIN-LANGUAGE SUMMARY"}</div><p>{tab === "clinician" ? summary.clinician_summary : summary.patient_summary}</p><div className="source-label"><span>◉</span> Generated from {summary.report_name}</div></div>
          </div>
          <div className="section-heading chat-heading"><div><span className="step">03</span><h2>Ask about this report</h2></div><span className="grounded-label"><i /> DOCUMENT GROUNDED</span></div>
          <div className="chat-box">
            {turns.length === 0 ? <div className="suggestions"><span>TRY ASKING</span><button onClick={() => void ask("What are the key findings in this report?")}>What are the key findings?</button><button onClick={() => void ask("Are there any values the report flags as abnormal?")}>Are any values flagged?</button><button onClick={() => void ask("What allergies or medications are mentioned?")}>What allergies or medications are mentioned?</button></div> : <div className="turns">{turns.map((turn, index) => <article className="turn" key={index}><div className="question-line"><span className="avatar">S</span><strong>{turn.question}</strong></div><div className="answer-line"><span className="assistant-avatar">V</span><div><p>{turn.answer}</p>{turn.sources.length > 0 && <small>Source: {turn.sources.join(", ")}</small>}<button className="speak-answer" onClick={() => speak(turn.answer)}>▶ Listen</button></div></div></article>)}<div ref={chatEnd} /></div>}
            <form className="ask-form" onSubmit={submitQuestion}><button type="button" className={`mic-button ${listening ? "listening" : ""}`} onClick={listen} aria-label="Speak a question">{listening ? "◉" : "♩"}</button><input value={question} onChange={e => setQuestion(e.target.value)} placeholder="Ask a question about the uploaded report…" disabled={busy} /><button type="submit" className="send-button" disabled={busy || !question.trim()}>{busy ? "…" : "Ask  ↗"}</button></form>
            <div className="chat-footnote">Answers use the uploaded report as context. Confirm important details in the source document.</div>
          </div>
        </>}
      </section>
    </section>
    <footer><span>VOXSURGE <b>·</b> STUDENT PROTOTYPE</span><span>FOR INFORMATION SUPPORT ONLY · NOT A MEDICAL DEVICE</span></footer>
  </main>;
}
