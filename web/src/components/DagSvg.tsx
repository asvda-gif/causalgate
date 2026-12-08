interface DagVar {
  name: string;
  observed: boolean;
  role: string;
  x: number;
  y: number;
}

interface DagSvgProps {
  variables: DagVar[];
  edges: string[][];
  treatment: string;
  outcome: string;
  controls: string[];
  biasNodeSets: string[][];
  isValid?: boolean;
  extraEdge?: [string, string] | null;
  interactive?: boolean;
  onToggleControl?: (name: string) => void;
}

export function DagSvg({
  variables,
  edges,
  treatment,
  outcome,
  controls,
  biasNodeSets,
  isValid = false,
  extraEdge,
  interactive = true,
  onToggleControl,
}: DagSvgProps) {
  const byName = new Map(variables.map((v) => [v.name, v]));
  const controlSet = new Set(controls);

  const biasEdgeKeys = new Set<string>();
  const biasNodes = new Set<string>();
  for (const path of biasNodeSets) {
    path.forEach((n) => biasNodes.add(n));
    for (let i = 0; i < path.length - 1; i++) {
      biasEdgeKeys.add(`${path[i]}|${path[i + 1]}`);
      biasEdgeKeys.add(`${path[i + 1]}|${path[i]}`);
    }
  }

  const allEdges: Array<{ src: string; dst: string; staged?: boolean }> = edges.map(
    ([src, dst]) => ({ src, dst })
  );
  if (extraEdge) {
    allEdges.push({ src: extraEdge[0], dst: extraEdge[1], staged: true });
  }

  const boxWidth = (name: string) => Math.max(96, name.length * 7.4 + 28);
  const boxHeight = 36;

  // Exact ray-to-rectangle border distance so arrows stop crisply outside every pill
  const borderDist = (ux: number, uy: number, halfW: number, halfH: number) => {
    const tx = Math.abs(ux) > 1e-4 ? halfW / Math.abs(ux) : 1e6;
    const ty = Math.abs(uy) > 1e-4 ? halfH / Math.abs(uy) : 1e6;
    return Math.min(tx, ty);
  };

  return (
    <svg viewBox="0 0 660 310" className="dag-svg" role="img" aria-label="Causal Directed Acyclic Graph">
      <defs>
        <pattern id="dag-dots" width="18" height="18" patternUnits="userSpaceOnUse">
          <circle cx="1.5" cy="1.5" r="1" fill="#e2e8f0" />
        </pattern>
        <marker id="arrow-normal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#94a3b8" />
        </marker>
        <marker id="arrow-valid" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#059669" />
        </marker>
        <marker id="arrow-bias" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#dc2626" />
        </marker>
        <marker id="arrow-staged" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#d97706" />
        </marker>
      </defs>

      <rect width="660" height="310" fill="#ffffff" />
      <rect width="660" height="310" fill="url(#dag-dots)" />

      {allEdges.map(({ src, dst, staged }, i) => {
        const a = byName.get(src);
        const b = byName.get(dst);
        if (!a || !b) return null;

        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 1;
        const ux = dx / dist;
        const uy = dy / dist;

        const padA = borderDist(ux, uy, boxWidth(a.name) / 2 + 5, boxHeight / 2 + 5);
        const padB = borderDist(ux, uy, boxWidth(b.name) / 2 + 9, boxHeight / 2 + 9);

        const x1 = a.x + ux * Math.min(padA, dist * 0.42);
        const y1 = a.y + uy * Math.min(padA, dist * 0.42);
        const x2 = b.x - ux * Math.min(padB, dist * 0.46);
        const y2 = b.y - uy * Math.min(padB, dist * 0.46);

        const isBias = biasEdgeKeys.has(`${src}|${dst}`);
        const isDirectCausal = isValid && !isBias && src === treatment && dst === outcome;

        const stroke = staged
          ? "#d97706"
          : isBias
          ? "#dc2626"
          : isDirectCausal
          ? "#059669"
          : "#94a3b8";
        const marker = staged
          ? "url(#arrow-staged)"
          : isBias
          ? "url(#arrow-bias)"
          : isDirectCausal
          ? "url(#arrow-valid)"
          : "url(#arrow-normal)";

        return (
          <line
            key={`${src}-${dst}-${i}`}
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke={stroke}
            strokeWidth={staged || isBias || isDirectCausal ? 2.4 : 1.5}
            strokeDasharray={staged ? "5 4" : undefined}
            markerEnd={marker}
          />
        );
      })}

      {variables.map((v) => {
        const isTrt = v.name === treatment;
        const isOut = v.name === outcome;
        const isCtrl = controlSet.has(v.name);
        const isBias = biasNodes.has(v.name) && !isTrt && !isOut;
        const canClick = interactive && v.observed && !isTrt && !isOut;
        const w = boxWidth(v.name);

        let fill = "#ffffff";
        let stroke = "#cbd5e1";
        let textFill = "#0f172a";
        let roleFill = "#64748b";

        if (!v.observed) {
          fill = isBias ? "#fef2f2" : "#f8fafc";
          stroke = isBias ? "#dc2626" : "#94a3b8";
          textFill = isBias ? "#991b1b" : "#475569";
          roleFill = isBias ? "#dc2626" : "#64748b";
        }
        if (isTrt) {
          fill = "#1e3a8a";
          stroke = "#1d4ed8";
          textFill = "#ffffff";
          roleFill = "#1d4ed8";
        } else if (isOut) {
          fill = "#f0fdfa";
          stroke = "#0d9488";
          textFill = "#115e59";
          roleFill = "#0f766e";
        } else if (isCtrl) {
          fill = isBias ? "#fef2f2" : "#fffbeb";
          stroke = isBias ? "#dc2626" : "#d97706";
          textFill = isBias ? "#991b1b" : "#92400e";
          roleFill = isBias ? "#dc2626" : "#b45309";
        } else if (isBias) {
          fill = "#fef2f2";
          stroke = "#dc2626";
          textFill = "#991b1b";
          roleFill = "#dc2626";
        }

        return (
          <g
            key={v.name}
            transform={`translate(${v.x}, ${v.y})`}
            className={canClick ? "dag-node-clickable" : undefined}
            onClick={() => canClick && onToggleControl?.(v.name)}
          >
            {isCtrl && (
              <rect
                x={-w / 2 - 4}
                y={-boxHeight / 2 - 4}
                width={w + 8}
                height={boxHeight + 8}
                rx={9}
                fill="none"
                stroke={isBias ? "#dc2626" : "#d97706"}
                strokeWidth={1.3}
                strokeDasharray="3 3"
              />
            )}
            <rect
              x={-w / 2}
              y={-boxHeight / 2}
              width={w}
              height={boxHeight}
              rx={6}
              fill={fill}
              stroke={stroke}
              strokeWidth={isTrt || isOut || isCtrl || isBias ? 1.8 : 1.3}
              strokeDasharray={v.observed ? undefined : "4 3"}
            />
            <text
              y={4}
              textAnchor="middle"
              fill={textFill}
              fontSize={11}
              fontFamily="'JetBrains Mono', ui-monospace, monospace"
              fontWeight={600}
            >
              {v.name}
            </text>
            <text
              y={31}
              textAnchor="middle"
              fill={roleFill}
              fontSize={9}
              fontFamily="'Inter', system-ui, sans-serif"
              fontWeight={700}
              letterSpacing="0.06em"
            >
              {isTrt
                ? "TREATMENT"
                : isOut
                ? "OUTCOME"
                : !v.observed
                ? "LATENT"
                : isCtrl
                ? "CONDITIONED"
                : v.role.replace("_", " ").toUpperCase()}
            </text>
          </g>
        );
      })}
    </svg>
  );
}