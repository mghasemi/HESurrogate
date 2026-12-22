import { PagePlaceholder } from "./PagePlaceholder";

export default function QualityGates() {
  return (
    <PagePlaceholder
      title="Quality Gates"
      phase="P5.1"
      summary="Standard ML gates plus FHE release gates: split-artifact SHA-256 integrity, clear-vs-FHE fidelity, max circuit bit-width and the encrypted sanity gate."
    />
  );
}
