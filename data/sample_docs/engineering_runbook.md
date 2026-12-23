# Production deployments
Production deployments run through the Release Pipeline from a reviewed pull request. The release owner verifies passing CI, an approved change record, and a successful staging smoke test before starting. Deployments are scheduled Tuesday through Thursday from 10:00 to 15:00 Pacific time. The release owner watches error rate and latency for 30 minutes after rollout.

# Rollback procedure
If an application error rate doubles or the main user flow fails after deployment, the release owner pauses rollout and starts rollback. Revert to the last healthy release through the Release Pipeline; do not patch production directly. Verify the health dashboard and run the smoke test after rollback. Record the release identifier, incident link, and recovery time in the change record.

# On-call and severity
The primary on-call engineer acknowledges a page within 10 minutes and posts an initial status update within 15 minutes. Severity 1 means a broad outage, confirmed data exposure, or loss of a critical service. Severity 2 means a major feature is unavailable with a workaround. The incident commander assigns roles, maintains the timeline, and sends status updates every 30 minutes for Severity 1 incidents.

# Backups and recovery
The database backup job runs every six hours and keeps 35 days of daily recovery points. The recovery point objective is six hours and the recovery time objective is four hours. The data platform team runs a restore drill each quarter and records the result in the Recovery Log. Page the data platform on-call if a scheduled backup is missed twice in a row.

# Service health checks
The service health dashboard tracks request success rate, p95 latency, queue depth, and dependency availability. Page the primary on-call if the five-minute success rate drops below 99 percent or p95 latency exceeds 800 milliseconds for 10 minutes. A warning alert creates a ticket when queue depth stays above 500 jobs for 15 minutes. Resolve alerts only after the metric remains healthy for 10 minutes.
