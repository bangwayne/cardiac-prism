import { Component, type ErrorInfo, type ReactNode } from 'react';

type Props = { children: ReactNode; onError: () => void; onRecover: () => Promise<void>; busy: boolean };
type State = { failed: boolean; recovering: boolean; message: string };

/** Keep study controls and autosave mounted if rendering the views fails. */
export default class ViewerErrorBoundary extends Component<Props, State> {
  state: State = { failed: false, recovering: false, message: '' };
  private mounted = false;

  componentDidMount() { this.mounted = true; }
  componentWillUnmount() { this.mounted = false; }
  static getDerivedStateFromError(): Partial<State> { return { failed: true }; }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('Image view rendering failed', error, info.componentStack);
    this.props.onError();
  }

  private recover = async () => {
    this.setState({ recovering: true, message: '' });
    try {
      await this.props.onRecover();
      if (this.mounted) this.setState({ failed: false, recovering: false });
    } catch (error) {
      if (this.mounted) this.setState({ recovering: false,
        message: error instanceof Error ? error.message : 'Could not reload the views. Please try again.' });
    }
  };

  render() {
    if (!this.state.failed) return this.props.children;
    return <div className="viewer-recovery" role="alert" data-testid="viewer-recovery">
      <strong>The image views stopped unexpectedly.</strong>
      <p>Completed edits remain in the study. An unfinished stroke may need to be repeated.</p>
      <p>You can still save the study and use your notes.</p>
      <button className="primary-button" disabled={this.state.recovering || this.props.busy} onClick={() => void this.recover()}>
        {this.state.recovering ? 'Reloading views…' : 'Reload views'}
      </button>
      {this.state.message && <p>{this.state.message}</p>}
    </div>;
  }
}
