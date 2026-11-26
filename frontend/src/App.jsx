
import { useState } from "react";

import MainLayout from "./components/layout/MainLayout";

export default function App() {
  const [activePage, setActivePage] = useState("dashboard");

  return (
    <MainLayout
      activePage={activePage}
      onNavigate={setActivePage}
    >
      <div>
        <h2>Welcome to The Healthy Machine</h2>

        <p style={{ color: "var(--color-muted)" }}>
          Intelligent predictive maintenance platform.
        </p>
      </div>
    </MainLayout>
  );
}
