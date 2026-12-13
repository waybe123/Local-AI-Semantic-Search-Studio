import React, { useEffect, useState } from "react";
import { api, NavPage } from "./api/client";
import { Sidebar } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import { CollectionExplorer } from "./pages/CollectionExplorer";
import { Collections } from "./pages/Collections";
import { Dashboard } from "./pages/Dashboard";
import { DocumentSearch } from "./pages/DocumentSearch";
import { DuplicateFinder } from "./pages/DuplicateFinder";
import { EvaluationStudio } from "./pages/EvaluationStudio";
import { IndexMonitor } from "./pages/IndexMonitor";
import { ModelLibrary } from "./pages/ModelLibrary";
import { Reports } from "./pages/Reports";
import { SemanticImageSearch } from "./pages/SemanticImageSearch";
import { Settings } from "./pages/Settings";
import { SimilarImageSearch } from "./pages/SimilarImageSearch";

export const App: React.FC = () => {
  const [page, setPage] = useState<NavPage>("dashboard");
  const [dashboard, setDashboard] = useState<any>(null);

  const loadDashboard = async () => {
    try {
      const data = await api.getDashboard();
      setDashboard(data);
    } catch {
      // ignore initial startup race
    }
  };

  useEffect(() => {
    loadDashboard();
  }, []);

  return (
    <div className="app-shell">
      <Sidebar activePage={page} onSelect={setPage} />
      <div className="main-area">
        <TopBar hardware={dashboard?.hardware} onRefresh={loadDashboard} />
        <main className="page-content">
          {page === "dashboard" && <Dashboard dashboard={dashboard} onNavigate={setPage} onReload={loadDashboard} />}
          {page === "collections" && <Collections onChanged={loadDashboard} />}
          {page === "models" && <ModelLibrary />}
          {page === "image-search" && <SemanticImageSearch onPickSimilar={() => setPage("similar-search")} />}
          {page === "similar-search" && <SimilarImageSearch />}
          {page === "doc-search" && <DocumentSearch />}
          {page === "duplicates" && <DuplicateFinder />}
          {page === "explorer" && <CollectionExplorer />}
          {page === "monitor" && <IndexMonitor />}
          {page === "evaluation" && <EvaluationStudio />}
          {page === "reports" && <Reports />}
          {page === "settings" && <Settings onSaved={loadDashboard} />}
        </main>
      </div>
    </div>
  );
};

export default App;
