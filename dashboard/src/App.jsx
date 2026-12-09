import React, { useEffect, useState } from 'react';
import { Moon, Sun } from 'lucide-react';
import {
  CalibrationSection,
  ComparisonSection,
  OverviewSection,
} from './components/ModelSections.jsx';
import {
  FairnessSection,
  ScorecardTableSection,
  StabilitySection,
  StrategySection,
} from './components/GovernanceSections.jsx';
import { ScoreApplicantSection } from './components/ScoreApplicantSection.jsx';

const TABS = [
  { id: 'overview', label: 'Overview & Distribution' },
  { id: 'comparison', label: 'ROC & KS Comparison' },
  { id: 'calibration', label: 'Calibration' },
  { id: 'stability', label: 'Stability (PSI)' },
  { id: 'scorecard', label: 'Scorecard Table' },
  { id: 'strategy', label: 'Strategy & Cutoffs' },
  { id: 'fairness', label: 'Fairness Check' },
  { id: 'score', label: 'Score an Applicant' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState('overview');
  const [theme, setTheme] = useState('light');

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h1>Credit Risk Scorecard &amp; Challenger Monitor</h1>
          <p className="topbar-sub">
            Lending Club Out-of-Time Validation · WoE Logistic Scorecard vs. Monotonic LightGBM
          </p>
        </div>
        <button
          type="button"
          className="theme-btn"
          aria-label="Toggle light or dark theme"
          onClick={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
        >
          {theme === 'light' ? <Moon size={16} /> : <Sun size={16} />}
          {theme === 'light' ? 'Dark Mode' : 'Light Mode'}
        </button>
      </header>

      <nav className="nav-tabs" role="tablist" aria-label="Dashboard sections">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={activeTab === tab.id}
            onClick={() => setActiveTab(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </nav>

      <main>
        {activeTab === 'overview' && <OverviewSection />}
        {activeTab === 'comparison' && <ComparisonSection />}
        {activeTab === 'calibration' && <CalibrationSection />}
        {activeTab === 'stability' && <StabilitySection />}
        {activeTab === 'scorecard' && <ScorecardTableSection />}
        {activeTab === 'strategy' && <StrategySection />}
        {activeTab === 'fairness' && <FairnessSection />}
        {activeTab === 'score' && <ScoreApplicantSection />}
      </main>
    </div>
  );
}
