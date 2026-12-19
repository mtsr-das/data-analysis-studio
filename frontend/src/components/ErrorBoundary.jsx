import React from "react";
export class ErrorBoundary extends React.Component {
  constructor(props) { super(props); this.state = { hasError: false, error: null }; }
  static getDerivedStateFromError(error) { return { hasError: true, error }; }
  render() {
    if (this.state.hasError) {
      return (
        <div className="p-6 m-4 rounded-xl border border-red-300 bg-red-50 text-red-900">
          <h2 className="text-lg font-bold mb-2">Application Recovery Notice</h2>
          <p className="text-sm mb-3">A rendering error occurred in this module. Your dataset in IndexedDB remains intact.</p>
          <pre className="text-xs bg-white p-2 rounded overflow-auto mb-3">{String(this.state.error)}</pre>
          <button onClick={() => this.setState({ hasError: false, error: null })} className="px-4 py-1.5 bg-red-700 text-white rounded text-sm">Recover Module</button>
        </div>
      );
    }
    return this.props.children;
  }
}
