import React from "react";
import { Navigate } from "react-router-dom";
import { useAuth } from "../../context/AuthContext";

export function ProtectedRoute({ children }: { children: React.ReactNode }) {
  const { doctor, loading } = useAuth();

  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-50 text-sm text-slate-600">
        Verifying clinician session...
      </div>
    );
  }

  if (!doctor) {
    return <Navigate to="/auth" replace />;
  }

  return <>{children}</>;
}
