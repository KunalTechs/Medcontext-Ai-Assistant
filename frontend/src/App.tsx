import { Suspense, lazy } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { ProtectedRoute } from "./components/common/ProtectedRoute";
import { AuthProvider } from "./context/AuthContext";
import { LandingPage } from "./pages/LandingPage";

const AuthPage = lazy(() =>
  import("./pages/AuthPage").then((m) => ({ default: m.AuthPage }))
);
const CaseWorkspace = lazy(() =>
  import("./pages/CaseWorkspace").then((m) => ({ default: m.CaseWorkspace }))
);
const DoctorDashboard = lazy(() =>
  import("./pages/DoctorDashboard").then((m) => ({ default: m.DoctorDashboard }))
);
const EvaluationMetricsPage = lazy(() =>
  import("./pages/EvaluationMetricsPage").then((m) => ({ default: m.EvaluationMetricsPage }))
);

function RouteFallback() {
  return (
    <div className="flex min-h-screen items-center justify-center bg-slate-50 text-xs font-medium text-slate-600">
      Loading workspace...
    </div>
  );
}

export function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Suspense fallback={<RouteFallback />}>
          <Routes>
            <Route path="/" element={<LandingPage />} />
            <Route path="/auth" element={<AuthPage />} />
            <Route path="/metrics" element={<EvaluationMetricsPage />} />
            <Route
              path="/dashboard"
              element={
                <ProtectedRoute>
                  <DoctorDashboard />
                </ProtectedRoute>
              }
            />
            <Route
              path="/cases/:caseId"
              element={
                <ProtectedRoute>
                  <CaseWorkspace />
                </ProtectedRoute>
              }
            />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </BrowserRouter>
    </AuthProvider>
  );
}

export default App;
