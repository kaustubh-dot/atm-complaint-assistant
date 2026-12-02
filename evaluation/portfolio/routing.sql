-- 1. Which issue labels are missed?
SELECT candidate, gold_issue,
       SUM(prediction IS NOT gold_issue) AS missed, COUNT(*) AS cases
FROM routing
WHERE suite = 'issue_validation'
GROUP BY candidate, gold_issue
ORDER BY candidate, gold_issue;

-- 2. Where does the workflow stop for answerable complaints?
SELECT candidate, gold_issue, stage, COUNT(*) AS cases,
       SUM(COUNT(*)) OVER (PARTITION BY candidate, gold_issue) AS answerable_cases
FROM routing
WHERE suite = 'draft_validation' AND answerable = 1
GROUP BY candidate, gold_issue, stage
ORDER BY candidate, gold_issue, stage;

-- 3. How many ambiguous issue complaints receive a draft?
SELECT candidate, gold_issue, SUM(has_draft) AS drafted, COUNT(*) AS ambiguous_cases
FROM routing
WHERE suite = 'issue_validation' AND gold_issue = 'review'
GROUP BY candidate, gold_issue
ORDER BY candidate, gold_issue;
