import { useEffect, useState } from 'react';
import { fetchJson } from './api.js';

export function useReport(path) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    fetchJson(path)
      .then((json) => {
        if (active) {
          setData(json);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (active) {
          setError(err.message || 'Failed to load data');
          setLoading(false);
        }
      });
    return () => {
      active = false;
    };
  }, [path]);

  return { data, loading, error };
}

export function StatusWrapper({ loading, error, label, children }) {
  if (loading) {
    return <div className="card loading-box" role="status">Loading {label}...</div>;
  }
  if (error) {
    return (
      <div className="card error-box" role="alert">
        <strong>Error loading {label}:</strong> {error}
      </div>
    );
  }
  return children;
}
