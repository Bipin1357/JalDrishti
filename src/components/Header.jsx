import React from 'react';

const navItems = [
  { id: 'dashboard', label: 'Dashboard' },
  { id: 'evidence', label: 'Evidence Form' },
  { id: 'map', label: 'Geo Map' },
  { id: 'analysis', label: 'CV Analysis' },
  { id: 'reports', label: 'Village Reports' },
];

export default function Header({ currentPage, onNavigate, isBackendOnline }) {
  return (
    <header className="header">
      <div className="header-content">
        <div className="header-top-row">
          {/* Brand Group */}
          <button
            className="brand-group"
            type="button"
            onClick={() => onNavigate('dashboard')}
            aria-label="JalDrishti Home"
          >
            <div className="brand-icon-wrapper" aria-hidden="true">
              <svg
                viewBox="0 0 24 24"
                width="24"
                height="24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z" />
                <path d="M12 12c0 2.5 1.5 4 3 4" strokeWidth="2" />
              </svg>
            </div>

            <div className="brand-text">
              <span className="brand-title">JalDrishti</span>
              <span className="brand-subtitle">Watershed Evidence Portal</span>
            </div>
          </button>

          {/* Live Backend Connection Status */}
          <div className="header-actions">
            <div
              className={`backend-badge ${isBackendOnline ? 'online' : 'offline'}`}
              title={isBackendOnline ? 'FastAPI backend connected at :8000' : 'Offline / Standalone mode'}
            >
              <span className="status-dot"></span>
              <span>{isBackendOnline ? 'Live Backend' : 'Offline Mode'}</span>
            </div>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="nav-tabs" aria-label="Main navigation">
          {navItems.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`nav-tab ${currentPage === item.id ? 'active' : ''}`}
              onClick={() => onNavigate(item.id)}
            >
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
      </div>
    </header>
  );
}
