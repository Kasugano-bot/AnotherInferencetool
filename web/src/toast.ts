export type ToastVariant = 'info' | 'success' | 'warning' | 'danger';

interface AriaNotifyDocument extends Document {
  ariaNotify?: (message: string, options?: { priority?: 'normal' | 'high' }) => void;
}

export class ToastManager {
  private region: HTMLElement;
  private liveAnnouncer: HTMLElement;
  private supportsPopover = Object.hasOwn(HTMLElement.prototype, 'popover');

  constructor(region: HTMLElement, liveAnnouncer: HTMLElement) {
    this.region = region;
    this.liveAnnouncer = liveAnnouncer;
  }

  private syncRegionVisibility(): void {
    const hasToasts = this.region.children.length > 0;
    if (this.supportsPopover) {
      try {
        if (hasToasts && !this.region.matches(':popover-open')) {
          this.region.showPopover();
        } else if (!hasToasts && this.region.matches(':popover-open')) {
          this.region.hidePopover();
        }
        return;
      } catch {
        // Fallback below
      }
    }
    this.region.classList.toggle('toast-region-open', hasToasts);
  }

  announce(message: string, priority: 'normal' | 'high' = 'normal'): void {
    const doc = document as AriaNotifyDocument;
    if (typeof doc.ariaNotify === 'function') {
      try {
        doc.ariaNotify(message, { priority });
        return;
      } catch {
        // Fallback to ARIA live region
      }
    }
    this.liveAnnouncer.textContent = '';
    window.requestAnimationFrame(() => {
      this.liveAnnouncer.textContent = message;
    });
  }

  show(message: string, variant: ToastVariant = 'info', durationMs = 4200): void {
    const priorFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;

    const toast = document.createElement('div');
    toast.className = `toast-item toast-${variant}`;

    const icon = document.createElement('span');
    icon.className = 'toast-icon';
    icon.setAttribute('aria-hidden', 'true');
    icon.textContent =
      variant === 'success'
        ? '✓'
        : variant === 'danger'
          ? '!'
          : variant === 'warning'
            ? '⚠'
            : 'i';

    const body = document.createElement('span');
    body.className = 'toast-msg';
    body.textContent = message;

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'toast-close';
    closeBtn.setAttribute('aria-label', '关闭通知');
    closeBtn.textContent = '×';

    toast.append(icon, body, closeBtn);
    this.region.appendChild(toast);

    while (this.region.children.length > 4) {
      this.region.firstElementChild?.remove();
    }

    this.syncRegionVisibility();
    this.announce(message, variant === 'danger' ? 'high' : 'normal');

    let timer: number | null = null;
    const dismiss = (manual: boolean) => {
      if (timer !== null) {
        window.clearTimeout(timer);
        timer = null;
      }
      const hadFocus = toast.contains(document.activeElement);
      const nextToast =
        (toast.nextElementSibling as HTMLElement | null) ??
        (toast.previousElementSibling as HTMLElement | null);
      toast.remove();
      this.syncRegionVisibility();

      if (manual && hadFocus) {
        const nextBtn = nextToast?.querySelector<HTMLButtonElement>('.toast-close');
        if (nextBtn) {
          nextBtn.focus();
        } else if (priorFocus && document.contains(priorFocus)) {
          priorFocus.focus();
        }
      }
    };

    closeBtn.addEventListener('click', () => dismiss(true));

    const scheduleDismiss = () => {
      if (durationMs <= 0) return;
      timer = window.setTimeout(() => {
        if (toast.matches(':focus-within, :hover')) {
          scheduleDismiss();
          return;
        }
        dismiss(false);
      }, durationMs);
    };
    scheduleDismiss();
  }
}
