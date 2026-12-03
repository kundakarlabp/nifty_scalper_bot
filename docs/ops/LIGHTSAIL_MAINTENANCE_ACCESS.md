# Lightsail maintenance access from GitHub

The manual **Lightsail maintenance access check** verifies that GitHub can
authenticate to AWS using a short-lived OIDC role, that the bot's Lightsail
instance is running, and that its configured Systems Manager node is online.
It cannot start a session, send shell commands, read private order files,
place orders, or change the bot or AWS resources. It does not replace the
existing guarded pull-based deployment. CI prohibits the AWS credential
action in all other workflows and restricts this one to the two metadata
calls, without SSH, Run Command or Session Manager access.

## One-time setup by the AWS and GitHub owner

1. In AWS Mumbai (`ap-south-1`), verify the Systems Manager managed node
   actually belongs to `niftyscalper2`. If it has not been registered,
   follow [AWS hybrid managed-node setup](https://docs.aws.amazon.com/systems-manager/latest/userguide/activations.html).
   Do not commit any activation code or broker credentials. Use the existing
   approved host-management route for that bootstrap; this workflow cannot
   register a node remotely. Check applicable Systems Manager tier and charges
   before enabling interactive sessions for a hybrid node.
2. In this GitHub repository, create a **lightsail-maintenance** environment,
   restrict deployments to the `main` branch and set an owner approval
   where supported. Protect `main` and restrict changes to workflows.
   Do not enable the AWS role before these restrictions are in place.
3. In AWS IAM, use the GitHub [OIDC provider and trust setup](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-aws).
   Use a dedicated role with `sts:AssumeRoleWithWebIdentity` trust, exact
   `aud=sts.amazonaws.com` and exact environment subject
   `repo:kundakarlabp/nifty_scalper_bot:environment:lightsail-maintenance`
   (or the exact equivalent if immutable/custom subjects are enabled).
   No wildcard subjects. Grant only `lightsail:GetInstance` against the
   exact `niftyscalper2` instance ARN and `ssm:DescribeInstanceInformation`
   in Mumbai. If an action requires `Resource: "*"`, restrict its region to
   `ap-south-1`. Do not grant `ssm:SendCommand`, `ssm:StartSession`,
   Lightsail key retrieval, or AWS write permissions to GitHub.
4. Add these two values as **environment secrets** in
   **lightsail-maintenance** (not permanent AWS access keys):
   - `AWS_LIGHTSAIL_AUDIT_ROLE_ARN`: the dedicated OIDC audit role ARN.
   - `AWS_NIFTY_SSM_MANAGED_NODE_ID`: the `mi-…` ID verified in step 1.
5. From GitHub Actions, run **Lightsail maintenance access check** on
   `main`. A successful result proves only that the access route can see
   the intended instance and the configured node is online. It does not
   grant GitHub host write access or certify broker state.

## Reconcile historical orders separately

After the access check passes, use an owner-authorized host session, not a
GitHub runner. Keep the bot in its normal maintenance state. Confirm current
Zerodha positions and pending orders; inspect a private copy of the bot's
state and compare exact order identities with the existing Console export.
Preserve unmatched or conflicting records, and do not remove any protection
or substitute a flat snapshot for historical fill evidence. Use the
[read-only reconciliation guide](../research/broker_tradebook_reconciliation.md)
before considering a backed-up on-host archive. Never publish the saved state,
raw order IDs, account data or the tradebook in CI logs or artifacts.
