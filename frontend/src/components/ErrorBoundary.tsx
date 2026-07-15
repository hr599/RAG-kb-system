import { Component, type ErrorInfo, type ReactNode } from "react";

interface State {
  hasError: boolean;
  error: Error | null;
}

/**
 * 错误边界：捕获子树渲染异常，避免整页白屏（开发期显示错误堆栈定位）。
 */
export class ErrorBoundary extends Component<{ children: ReactNode }, State> {
  state: State = { hasError: false, error: null };

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    // eslint-disable-next-line no-console
    console.error("ErrorBoundary 捕获：", error, info.componentStack);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="flex h-full flex-col items-center justify-center gap-3 p-8">
          <h2 className="font-display text-xl text-seal">渲染出错</h2>
          <pre className="max-w-2xl overflow-auto rounded-card bg-surface-sunken p-4 font-mono text-xs text-ink">
            {this.state.error?.message}
            {"\n\n"}
            {this.state.error?.stack}
          </pre>
          <button
            className="rounded-lg border border-hairline bg-surface px-4 py-2 text-sm hover:bg-surface-sunken"
            onClick={() => this.setState({ hasError: false, error: null })}
          >
            重试
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
