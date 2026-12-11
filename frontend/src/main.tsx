import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import "./index.css";
import { AuthProvider, useAuth } from "./auth";
import Layout from "./components/Layout";
import { Login, OAuthCallback, Register } from "./pages/AuthPages";
import Dashboard from "./pages/Dashboard";
import Landing from "./pages/Landing";
import { CaseDetail, Cases } from "./pages/Cases";
import NewAnalysis from "./pages/NewAnalysis";
import AnalysisView from "./pages/AnalysisView";
import History from "./pages/History";
import Notifications from "./pages/Notifications";
import Models from "./pages/Models";
import Admin from "./pages/Admin";
import Profile from "./pages/Profile";

function Guard() {
  const { user, loading } = useAuth();
  if (loading) return <p className="p-8 text-mute">Loading…</p>;
  return user ? <Layout /> : <Navigate to="/login" replace />;
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <BrowserRouter>
      <AuthProvider>
        <Routes>
          <Route path="/" element={<Landing />} />
          <Route path="/login" element={<Login />} />
          <Route path="/register" element={<Register />} />
          <Route path="/oauth" element={<OAuthCallback />} />
          <Route element={<Guard />}>
            <Route path="dashboard" element={<Dashboard />} />
            <Route path="cases" element={<Cases />} />
            <Route path="cases/:id" element={<CaseDetail />} />
            <Route path="cases/:id/new" element={<NewAnalysis />} />
            <Route path="analyses/:id" element={<AnalysisView />} />
            <Route path="history" element={<History />} />
            <Route path="notifications" element={<Notifications />} />
            <Route path="models" element={<Models />} />
            <Route path="admin" element={<Admin />} />
            <Route path="profile" element={<Profile />} />
          </Route>
        </Routes>
      </AuthProvider>
    </BrowserRouter>
  </React.StrictMode>
);
