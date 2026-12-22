/**
 * P1.4 (b) — Experiment Design (DoE).
 *
 * Three-step external design workflow: variables → Latin-hypercube initial plan
 * → GP-LCB next-point suggestion. Design of experiments proposes where to look for
 * expensive external/simulated runs; it does not train, score or register models,
 * and results are entered manually. Plaintext only.
 */

import { useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";

import { describeTask, initialPlan, suggestNext, taskEDA } from "../api";
import type { DesignVariable, LatinHypercubeResponse, SuggestNextResponse } from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  KeyValues,
  Table,
  downloadBlob,
  fmtNum,
} from "../components/ui";
import { useTask } from "../layout/tasks";

function toCsv(columns: string[], rows: Array<Array<number | string>>): string {
  return [columns.join(","), ...rows.map((row) => row.join(","))].join("\n");
}

/** Parse "x1,x2,...,y" rows; the last column is the observed objective (minimised). */
function parseObservations(
  text: string,
  dims: number,
): { samples: number[][]; values: number[] } | string {
  const lines = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (!lines.length) return "Enter at least two observation rows.";
  const rows: number[][] = [];
  for (const line of lines) {
    const cells = line.split(/[,\s;]+/).filter(Boolean).map(Number);
    if (cells.length !== dims + 1 || cells.some((value) => !Number.isFinite(value))) {
      return `Each row needs ${dims} input value(s) followed by the measured result, all numeric (bad row: “${line}”).`;
    }
    rows.push(cells);
  }
  if (rows.length < 2) {
    return "Enter at least two runs — the surrogate needs two observations to suggest the next point.";
  }
  return {
    samples: rows.map((row) => row.slice(0, dims)),
    values: rows.map((row) => row[dims]),
  };
}

export default function Design() {
  const { task } = useTask();
  const [variables, setVariables] = useState<DesignVariable[]>([
    { name: "x1", low: 0, high: 1 },
    { name: "x2", low: 0, high: 1 },
  ]);
  const [nSamples, setNSamples] = useState(10);
  const [randomState, setRandomState] = useState(0);
  const [plan, setPlan] = useState<LatinHypercubeResponse | null>(null);
  const [observations, setObservations] = useState("");
  const [parseError, setParseError] = useState<string | null>(null);
  const [nCandidates, setNCandidates] = useState(1000);
  const [beta, setBeta] = useState(2);
  const [suggestion, setSuggestion] = useState<SuggestNextResponse | null>(null);

  const describeQ = useQuery({
    queryKey: ["task-description", task],
    queryFn: () => describeTask(task),
    enabled: !!task,
    retry: false,
  });
  // Numeric observed ranges are a convenience prefill, not safe extrapolation limits.
  const edaQ = useQuery({
    queryKey: ["dataset-eda", task, "observed-ranges"],
    queryFn: () => taskEDA(task, "train", { tier: 1, max_rows: 2000 }),
    enabled: !!task && (describeQ.data?.partitions ?? []).some((p) => p.name === "train"),
    retry: false,
  });

  const observedRanges = useMemo(() => {
    const missing = (edaQ.data?.missing as Record<string, unknown> | undefined) ?? {};
    const columns = Array.isArray(missing.columns)
      ? (missing.columns as Array<Record<string, unknown>>)
      : [];
    const target = describeQ.data?.config?.target as string | undefined;
    const ignored = new Set((describeQ.data?.config?.ignored_columns as string[] | undefined) ?? []);
    return columns
      .filter((column) => {
        const name = String(column.column);
        const summary = column.numeric_summary as Record<string, unknown> | null | undefined;
        return (
          name !== target &&
          !ignored.has(name) &&
          summary &&
          typeof summary.min === "number" &&
          typeof summary.max === "number" &&
          summary.min < summary.max
        );
      })
      .slice(0, 12)
      .map((column) => {
        const summary = column.numeric_summary as Record<string, number>;
        return {
          name: String(column.column),
          low: Number(summary.min),
          high: Number(summary.max),
        };
      });
  }, [edaQ.data, describeQ.data]);

  const updateVariable = (index: number, patch: Partial<DesignVariable>) => {
    setVariables((current) =>
      current.map((variable, position) => (position === index ? { ...variable, ...patch } : variable)),
    );
    setPlan(null);
  };
  const addVariable = () => {
    setVariables((current) => [...current, { name: `x${current.length + 1}`, low: 0, high: 1 }]);
    setPlan(null);
  };
  const removeVariable = (index: number) => {
    setVariables((current) => current.filter((_, position) => position !== index));
    setPlan(null);
  };

  const variablesError = (): string | null => {
    if (!variables.length) return "Define at least one variable.";
    const names = variables.map((variable) => variable.name.trim());
    if (names.some((name) => !name)) return "Every variable needs a name.";
    if (new Set(names).size !== names.length) return "Variable names must be unique.";
    if (variables.some((variable) => !(Number(variable.low) < Number(variable.high)))) {
      return "Each variable needs low < high.";
    }
    return null;
  };
  const varError = variablesError();

  const planMutation = useMutation({
    mutationFn: () =>
      initialPlan(variables, { n_samples: Number(nSamples), random_state: Number(randomState) }),
    onSuccess: (response) => {
      setPlan(response);
      setSuggestion(null);
    },
  });

  const suggestMutation = useMutation({
    mutationFn: () => {
      const parsed = parseObservations(observations, variables.length);
      if (typeof parsed === "string") throw new Error(parsed);
      setParseError(null);
      return suggestNext({
        variables,
        samples: parsed.samples,
        values: parsed.values,
        n_candidates: Number(nCandidates),
        beta: Number(beta),
        random_state: Number(randomState),
      });
    },
    onSuccess: (response) => setSuggestion(response),
    onError: (error) => setParseError(error instanceof Error ? error.message : String(error)),
  });

  const observationPlaceholder = variables.map((variable) => variable.name).join(",") + ",objective";

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Experiment Design</h1>
        </div>
        <EmptyState
          title="Select a task"
          hint="Pick a task in the top bar (its observed numeric ranges can prefill the design variables)."
        />
      </div>
    );
  }

  const candidate = Array.isArray(suggestion?.result?.candidate)
    ? (suggestion?.result?.candidate as number[])
    : null;

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Experiment Design</h1>
          <Badge tone="info">{task}</Badge>
        </div>
        <p className="page-desc">
          Design of experiments for expensive external or simulated runs. This page proposes
          <em> where to look</em> (initial Latin-hypercube plan, then a GP-LCB next point that
          minimises a scalar result you paste in); it does not train, score or register models, and
          it reads no result from the task automatically.
        </p>
      </div>

      <Card title="How this workflow works" sub="Three steps; results are pasted back manually.">
        <ol className="step-list">
          <li>
            <strong>Variables:</strong> bounded continuous numeric factors, with low &lt; high.
            Observed ranges are descriptive, not safe extrapolation limits.
          </li>
          <li>
            <strong>Initial plan:</strong> a space-filling Latin-hypercube sample. Download it and
            evaluate every point outside HESurrogate.
          </li>
          <li>
            <strong>Next point:</strong> paste the measured results (one row per run, objective
            last) and request a GP-LCB candidate <strong>minimising</strong> the scalar result.
            At least two runs are required.
          </li>
        </ol>
        <div className="hint">
          Unsupported here: categorical factors, explicit constraints, and multi-objective
          objectives. For model search with FHE budgets use Experiments instead.
        </div>
      </Card>

      <Card
        title="Step 1 — Variables"
        sub={observedRanges.length ? "Observed numeric ranges from the train partition are available as a prefill." : "Define the continuous numeric factors."}
        actions={
          observedRanges.length ? (
            <button
              type="button"
              className="btn small"
              onClick={() => {
                setVariables(observedRanges);
                setPlan(null);
              }}
            >
              Import observed ranges ({observedRanges.length})
            </button>
          ) : null
        }
      >
        <Table
          columns={["Name", "Low", "High", ""]}
          rows={variables}
          keyOf={(_, index) => String(index)}
          render={(variable, index) => [
            <td key="n">
              <input
                aria-label={`Variable ${index + 1} name`}
                value={variable.name}
                onChange={(event) => updateVariable(index, { name: event.target.value })}
              />
            </td>,
            <td key="l">
              <input
                aria-label={`Variable ${index + 1} low`}
                type="number"
                value={variable.low}
                onChange={(event) => updateVariable(index, { low: Number(event.target.value) })}
              />
            </td>,
            <td key="h">
              <input
                aria-label={`Variable ${index + 1} high`}
                type="number"
                value={variable.high}
                onChange={(event) => updateVariable(index, { high: Number(event.target.value) })}
              />
            </td>,
            <td key="r">
              <button type="button" className="btn small" onClick={() => removeVariable(index)}>
                Remove
              </button>
            </td>,
          ]}
        />
        <div className="row" style={{ marginTop: 10, alignItems: "center" }}>
          <button type="button" className="btn" onClick={addVariable}>
            Add variable
          </button>
          {varError && <span className="err-text">{varError}</span>}
        </div>
      </Card>

      <Card title="Step 2 — Latin-hypercube initial plan" sub="Space-filling sample over the bounded variables.">
        <div className="row">
          <div className="field" style={{ flex: "0 0 150px" }}>
            <label htmlFor="dg-n">Samples</label>
            <input
              id="dg-n"
              type="number"
              min={1}
              max={10000}
              value={nSamples}
              onChange={(event) => setNSamples(Number(event.target.value))}
            />
          </div>
          <div className="field" style={{ flex: "0 0 150px" }}>
            <label htmlFor="dg-seed">Random state</label>
            <input
              id="dg-seed"
              type="number"
              value={randomState}
              onChange={(event) => setRandomState(Number(event.target.value))}
            />
          </div>
          <button
            type="button"
            className="btn primary"
            disabled={!!varError || planMutation.isPending}
            onClick={() => planMutation.mutate()}
          >
            {planMutation.isPending ? "Generating…" : "Generate initial plan"}
          </button>
        </div>
        {planMutation.isError && <ErrorNote error={planMutation.error} />}
        {plan && (
          <div style={{ marginTop: 12 }}>
            <div className="row" style={{ alignItems: "center", marginBottom: 8 }}>
              <Badge tone="ok">{plan.points.length} point(s)</Badge>
              <button
                type="button"
                className="btn small"
                onClick={() =>
                  downloadBlob(
                    `design-${task}-initial-plan.csv`,
                    new Blob([toCsv(plan.columns, plan.points)], { type: "text/csv" }),
                  )
                }
              >
                Download CSV
              </button>
            </div>
            <Table
              columns={["#", ...plan.columns]}
              rows={plan.points.map((point, index) => ({ index, point }))}
              keyOf={(row) => String(row.index)}
              render={(row) => [
                <td key="i">{row.index + 1}</td>,
                ...row.point.map((value, columnIndex) => (
                  <td key={`${row.index}-${columnIndex}`} className="mono-cell">
                    {fmtNum(value, 4)}
                  </td>
                )),
              ]}
            />
          </div>
        )}
      </Card>

      <Card
        title="Step 3 — GP-LCB next-point suggestion"
        sub="Paste one row per completed run: variable values in order, then the scalar result (minimised)."
      >
        <div className="field">
          <label htmlFor="dg-observations">Observed runs (CSV rows, one per line)</label>
          <textarea
            id="dg-observations"
            rows={5}
            value={observations}
            placeholder={observationPlaceholder}
            onChange={(event) => {
              setObservations(event.target.value);
              setParseError(null);
            }}
            spellCheck={false}
          />
        </div>
        <div className="row">
          <div className="field" style={{ flex: "0 0 170px" }}>
            <label htmlFor="dg-candidates">Candidate pool</label>
            <input
              id="dg-candidates"
              type="number"
              min={1}
              max={10000}
              value={nCandidates}
              onChange={(event) => setNCandidates(Number(event.target.value))}
            />
          </div>
          <div className="field" style={{ flex: "0 0 140px" }}>
            <label htmlFor="dg-beta">beta (LCB weight)</label>
            <input
              id="dg-beta"
              type="number"
              min={0.01}
              step={0.1}
              value={beta}
              onChange={(event) => setBeta(Number(event.target.value))}
            />
          </div>
          <button
            type="button"
            className="btn primary"
            disabled={!!varError || suggestMutation.isPending}
            onClick={() => suggestMutation.mutate()}
          >
            {suggestMutation.isPending ? "Fitting GP…" : "Suggest next point"}
          </button>
        </div>
        {parseError && <div className="error-note">{parseError}</div>}
        {suggestMutation.isError && <ErrorNote error={suggestMutation.error} />}
        {suggestion && (
          <div className="stack" style={{ marginTop: 12 }}>
            {candidate && (
              <Table
                columns={["Variable", "Suggested value"]}
                rows={suggestion.columns.map((column, index) => ({
                  column,
                  value: candidate[index],
                }))}
                keyOf={(row) => row.column}
                render={(row) => [
                  <td key="c" className="mono-cell">{row.column}</td>,
                  <td key="v" className="mono-cell">{fmtNum(row.value, 6)}</td>,
                ]}
              />
            )}
            <KeyValues
              rows={[
                ["Predicted mean", fmtNum(suggestion.result.predicted_mean, 6)],
                ["Predicted std", fmtNum(suggestion.result.predicted_std, 6)],
                ["Acquisition value", fmtNum(suggestion.result.acquisition_value, 6)],
                ["Acquisition", String(suggestion.result.acquisition ?? "—")],
                ["Kernel", String(suggestion.result.surrogate_kernel ?? "—")],
                ["Observations used", fmtNum(suggestion.result.observations_used)],
                ["Direction", String(suggestion.result.optimization_direction ?? "minimize")],
              ]}
            />
            <div className="hint">
              {String(
                suggestion.result.interpretation ??
                  "Surrogate-based candidate only; the objective was not evaluated and constraints were not checked.",
              )}
            </div>
          </div>
        )}
        {/* Keep StatusBadge referenced for parity with job-backed pages? not used here. */}
      </Card>
    </div>
  );
}
