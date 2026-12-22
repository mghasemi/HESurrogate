/**
 * Toast/banner region: renders the notification store (API failures pushed by
 * the fetch wrapper, plus page-level notices) in the shell's corner.
 */

import { useSyncExternalStore } from "react";
import { X } from "lucide-react";

import {
  clearNotifications,
  dismissNotification,
  getNotifications,
  subscribeNotifications,
} from "../api";

export default function NotificationRegion() {
  const notifications = useSyncExternalStore(subscribeNotifications, getNotifications);

  if (!notifications.length) return null;

  return (
    <div className="toast-region" role="region" aria-label="Notifications" aria-live="polite">
      <button type="button" className="btn small toast-clear" onClick={() => clearNotifications()}>
        Clear all
      </button>
      {notifications.map((item) => (
        <div key={item.id} className={`toast toast-${item.level}`} role="alert">
          <div className="toast-head">
            {item.title && <strong>{item.title}</strong>}
            {item.status !== undefined && (
              <span className="toast-meta">
                {item.status} {item.code}
              </span>
            )}
            <button
              type="button"
              className="toast-close"
              aria-label={`Dismiss "${item.message}"`}
              onClick={() => dismissNotification(item.id)}
            >
              <X size={14} />
            </button>
          </div>
          <div className="toast-message">{item.message}</div>
          {item.requestId && <div className="toast-request">request {item.requestId}</div>}
        </div>
      ))}
    </div>
  );
}
