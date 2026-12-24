import { Component, type ErrorInfo, type ReactNode } from "react";
import { AlertCircle } from "lucide-react";
import { Button } from "@/components/ui/button";

export interface ErrorBoundaryProps {
  scope?: string;
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class ErrorBoundary extends Component<
  ErrorBoundaryProps,
  ErrorBoundaryState
> {
  state: ErrorBoundaryState = { hasError: false, errorMessage: "" };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error.message || "Unexpected rendering error.",
    };
  }

  componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Intentionally omit raw stack traces in production UI.
  }

  private handleReset = () => {
    this.setState({ hasError: false, errorMessage: "" });
  };

  render() {
    if (this.state.hasError) {
      const label = this.props.scope ?? "View";
      return (
        <div
          role="alert"
          aria-live="assertive"
          className="flex flex-col items-start gap-3 border border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] p-6"
        >
          <div className="flex items-center gap-2 text-sm font-semibold text-[var(--verdict-escalate-fg)]">
            <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{label} failed to render</span>
          </div>
          <p className="max-w-[68ch] text-sm text-[var(--verdict-escalate-fg)]">
            {this.state.errorMessage}
          </p>
          <Button variant="outline" onClick={this.handleReset}>
            Retry
          </Button>
        </div>
      );
    }
    return this.props.children;
  }
}
