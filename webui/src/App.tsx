import { Suspense, lazy } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Route, Routes } from "react-router-dom";

import { Loading } from "./components/ui";
import { AuthProvider } from "./layout/auth";
import Shell from "./layout/Shell";
import { TaskProvider } from "./layout/tasks";

// Route-level code splitting: each page is its own chunk so the initial load
// only pays for the shell plus the first route. Keep new pages lazy-imported.
const DashboardPage = lazy(() => import("./pages/Dashboard"));
const ProjectsPage = lazy(() => import("./pages/Projects"));
const DatasetsPage = lazy(() => import("./pages/Datasets"));
const ComparePage = lazy(() => import("./pages/Compare"));
const LinkagePage = lazy(() => import("./pages/Linkage"));
const CohortReportPage = lazy(() => import("./pages/CohortReport"));
const PreprocessingPage = lazy(() => import("./pages/Preprocessing"));
const FeatureAnalysisPage = lazy(() => import("./pages/FeatureAnalysis"));
const DesignPage = lazy(() => import("./pages/Design"));
const ExperimentsPage = lazy(() => import("./pages/Experiments"));
const EvaluationPage = lazy(() => import("./pages/Evaluation"));
const ExplainPage = lazy(() => import("./pages/Explain"));
const BundlesPage = lazy(() => import("./pages/Bundles"));
const FederationPage = lazy(() => import("./pages/Federation"));
const QualityGatesPage = lazy(() => import("./pages/QualityGates"));
const RegistryPage = lazy(() => import("./pages/Registry"));
const EvaluationKeysPage = lazy(() => import("./pages/EvaluationKeys"));
const InferencePage = lazy(() => import("./pages/Inference"));
const JobsPage = lazy(() => import("./pages/Jobs"));
const LogsPage = lazy(() => import("./pages/Logs"));
const SettingsPage = lazy(() => import("./pages/Settings"));
const NotFoundPage = lazy(() => import("./pages/NotFound"));

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } },
});

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <TaskProvider>
          <BrowserRouter>
            <Suspense fallback={<Loading label="Loading…" />}>
              <Routes>
                <Route element={<Shell />}>
                  <Route index element={<DashboardPage />} />
                  <Route path="projects" element={<ProjectsPage />} />
                  <Route path="datasets" element={<DatasetsPage />} />
                  <Route path="compare" element={<ComparePage />} />
                  <Route path="linkage" element={<LinkagePage />} />
                  <Route path="cohort-report" element={<CohortReportPage />} />
                  <Route path="preprocessing" element={<PreprocessingPage />} />
                  <Route path="features" element={<FeatureAnalysisPage />} />
                  <Route path="design" element={<DesignPage />} />
                  <Route path="experiments" element={<ExperimentsPage />} />
                  <Route path="evaluation" element={<EvaluationPage />} />
                  <Route path="explain" element={<ExplainPage />} />
                  <Route path="bundles" element={<BundlesPage />} />
                  <Route path="federation" element={<FederationPage />} />
                  <Route path="quality-gates" element={<QualityGatesPage />} />
                  <Route path="registry" element={<RegistryPage />} />
                  <Route path="keys" element={<EvaluationKeysPage />} />
                  <Route path="inference" element={<InferencePage />} />
                  <Route path="jobs" element={<JobsPage />} />
                  <Route path="logs" element={<LogsPage />} />
                  <Route path="settings" element={<SettingsPage />} />
                  <Route path="*" element={<NotFoundPage />} />
                </Route>
              </Routes>
            </Suspense>
          </BrowserRouter>
        </TaskProvider>
      </AuthProvider>
    </QueryClientProvider>
  );
}
