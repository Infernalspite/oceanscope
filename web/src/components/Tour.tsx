/** Public outreach: guided tours that set the view step by step, with a plain-language caption. */
import { useEffect, useState } from "react";
import { json, type Tour, type TourStep } from "../api";

export default function Tours({ onStep, onClose }: { onStep: (step: TourStep) => void; onClose: () => void }) {
  const [tours, setTours] = useState<Tour[]>([]);
  const [chosen, setChosen] = useState<Tour | null>(null);
  const [step, setStep] = useState(0);
  const [message, setMessage] = useState("");

  useEffect(() => {
    json<Tour[]>("/api/tours")
      .then(setTours)
      .catch((e: Error) => setMessage(e.message));
  }, []);

  useEffect(() => {
    if (chosen) onStep(chosen.steps[step]);
  }, [chosen, step]);

  return (
    <div className="tour">
      {!chosen && (
        <>
          <h3>Take a tour of the ocean</h3>
          {tours.map((t) => (
            <p key={t.id}>
              <button
                onClick={() => {
                  setStep(0);
                  setChosen(t);
                }}
              >
                {t.title}
              </button>{" "}
              {t.summary}
            </p>
          ))}
          {message && <p>{message}</p>}
        </>
      )}
      {chosen && (
        <>
          <h3>{chosen.steps[step].title}</h3>
          <p>{chosen.steps[step].text}</p>
          <div className="row">
            <button disabled={step === 0} onClick={() => setStep(step - 1)}>
              Back
            </button>
            <button disabled={step === chosen.steps.length - 1} onClick={() => setStep(step + 1)}>
              Next
            </button>
            <span className="muted">
              {step + 1} / {chosen.steps.length}
            </span>
            <button onClick={() => setChosen(null)}>All tours</button>
          </div>
        </>
      )}
      <button className="close" onClick={onClose} aria-label="Leave the tours">
        ✕
      </button>
    </div>
  );
}
