-- name: site_snapshot
-- Per-site performance to month 14
WITH m AS (SELECT site_id, sum(enrolled) AS enrolled, sum(screened) AS screened, count(*) AS active_months FROM site_month GROUP BY site_id)
SELECT s.site_id, s.country, s.patient_pool, s.pi_prior_trials, s.coordinators, s.activation_month, s.activation_delay,
       m.enrolled, m.screened, m.active_months, round(m.enrolled*1.0/m.active_months,2) AS enroll_per_month,
       round(100.0*(1-m.enrolled*1.0/nullif(m.screened,0)),1) AS screen_fail_pct
FROM sites s JOIN m USING (site_id);

-- name: cumulative
-- Actual cumulative enrollment by month
SELECT month, sum(enrolled) AS enrolled, sum(sum(enrolled)) OVER (ORDER BY month) AS cumulative FROM site_month GROUP BY month ORDER BY month;

-- name: recent_rate
-- Enrollment per month over the last 3 months
SELECT avg(m_enr) AS recent_monthly FROM (SELECT month, sum(enrolled) AS m_enr FROM site_month WHERE month >= 12 GROUP BY month);

-- name: dropout
SELECT count(*) FILTER (WHERE outcome='Enrolled') AS enrolled_patients, sum(dropped_out) AS dropouts,
       round(100.0*sum(dropped_out)/count(*) FILTER (WHERE outcome='Enrolled'),1) AS dropout_pct FROM log;
