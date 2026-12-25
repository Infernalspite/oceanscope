/** A thin React wrapper around Plotly, with the dark theme used by every chart. */
import Plotly from "plotly.js-dist-min";
import { useEffect, useRef } from "react";

interface Props {
  data: Plotly.Data[];
  layout?: Partial<Plotly.Layout>;
  height?: number;
}

export default function Chart({ data, layout, height = 260 }: Props) {
  const node = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!node.current) return;
    void Plotly.react(
      node.current,
      data,
      {
        height,
        margin: { l: 48, r: 12, t: 24, b: 40 },
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: { color: "#cfe3f5", size: 11 },
        legend: { orientation: "h", y: -0.2 },
        ...layout,
        // the default grid is near-white, which on this background reads as data
        xaxis: { gridcolor: "#22364a", zerolinecolor: "#22364a", ...layout?.xaxis },
        yaxis: { gridcolor: "#22364a", zerolinecolor: "#22364a", ...layout?.yaxis },
      },
      { displayModeBar: false, responsive: true },
    );
  }, [data, layout, height]);
  useEffect(() => {
    const element = node.current;
    return () => {
      if (element) Plotly.purge(element);
    };
  }, []);
  return <div ref={node} />;
}
