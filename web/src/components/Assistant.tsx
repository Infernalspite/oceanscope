/** Ask about the ocean in words. The answers are built from this platform's data by a language model. */
import { useEffect, useRef, useState } from "react";
import { json, post, type Answer, type Turn } from "../api";

interface Props {
  hidden: boolean;
  date: string;
  point: { lat: number; lon: number } | null;
}

export default function Assistant({ hidden, date, point }: Props) {
  const [turns, setTurns] = useState<(Turn & { looked?: string })[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [available, setAvailable] = useState(true);
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    json<{ available: boolean }>("/api/assistant")
      .then((status) => setAvailable(status.available))
      .catch(() => setAvailable(false));
  }, []);
  // braces matter: newer browsers return a promise here, and React would take it for a clean-up function
  useEffect(() => {
    end.current?.scrollIntoView({ block: "nearest" });
  }, [turns, busy]);

  const where = point ? ` The position I am looking at is ${point.lat.toFixed(2)} N, ${point.lon.toFixed(2)} E.` : "";

  const send = () => {
    const text = question.trim();
    if (!text || busy) return;
    const history = turns.slice(-10).map(({ role, content }) => ({ role, content: content.slice(0, 8000) }));
    setTurns((before) => [...before, { role: "user", content: text }]);
    setQuestion("");
    setBusy(true);
    setMessage("");
    post<Answer>("/api/assistant", { question: `${text}\n\n(The day shown in the viewer is ${date}.${where})`, history })
      .then((answer) => {
        const looked = [...new Set(answer.used.filter((u) => !u.failed).map((u) => u.tool.replace(/_/g, " ")))];
        setTurns((before) => [...before, { role: "assistant", content: answer.answer, looked: looked.join(", ") }]);
      })
      .catch((e: Error) => {
        setTurns((before) => before.slice(0, -1));
        setQuestion(text);
        setMessage(e.message);
      })
      .finally(() => setBusy(false));
  };

  return (
    <section className="panel chat" hidden={hidden}>
      <h3>Ask about the ocean</h3>
      {!available && <p className="muted">The assistant needs ANTHROPIC_API_KEY in the server&apos;s .env file.</p>}
      {turns.map((turn, k) => (
        <div key={k} className={`turn ${turn.role}`}>
          <p>{turn.content}</p>
          {turn.looked && <p className="muted">Looked up: {turn.looked}</p>}
        </div>
      ))}
      {busy && <p className="muted">Looking it up…</p>}
      <div ref={end} />
      {message && <p className="muted">{message}</p>}
      <textarea
        rows={3}
        maxLength={1800}
        value={question}
        placeholder="How warm is it at 100 m here, and is that unusual?"
        onChange={(e) => setQuestion(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            send();
          }
        }}
      />
      <button onClick={send} disabled={busy || !available || !question.trim()}>
        Ask
      </button>
    </section>
  );
}
