
export default function Header({ activePage }) {
  const pageTitles = {
    dashboard: "Dashboard",
    prediction: "New Prediction",
    models: "Machine Learning Models",
    evaluation: "Model Evaluation",
  };

  return (
    <header className="header">
      <div>
        <span className="header-breadcrumb">
          THE HEALTHY MACHINE / WORKSPACE
        </span>

        <h1>{pageTitles[activePage] || "Dashboard"}</h1>
      </div>

      <div className="header-right">
        <div className="environment-badge">
          <span className="status-indicator" />
          LOCAL ENVIRONMENT
        </div>

        <div className="header-avatar">AI</div>
      </div>
    </header>
  );
}
