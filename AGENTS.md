# Agent Guidelines

This document contains troubleshooting information and guidelines for Claude agents working with this repository.

## Database Schema Errors - STOP EXECUTION

**Critical Infrastructure Error**: If you encounter any database column errors such as:
- `column users.onboarding_integration_step does not exist`
- `relation does not exist`
- `column does not exist`

**Immediately:**
1. **STOP all task execution**
2. **Report**: "Database schema incomplete - requires admin intervention"
3. **Do NOT attempt code fixes or migrations**
4. This is a system-level issue that blocks all agent operations

This is a critical blocking error - do not proceed with any other tasks until resolved by administrators.

## Database Prerequisites

**Before starting any coding tasks:**

1. **Database must be running and accessible**
2. **If you encounter 'column users.onboarding_integration_step does not exist'**:
   - This is a system infrastructure issue
   - Contact administrators for database schema setup
   - Do NOT attempt to fix schema yourself
   - Cannot proceed with coding tasks until resolved

**Error Pattern**: Database column errors indicate missing migrations - requires admin intervention.

## System Requirements

Before running agents:

1. **Ensure database is properly initialized** with all required columns
2. **Check agent system status** before beginning tasks
3. **If agent fails to start**, verify database schema is up to date

Common error: `column users.onboarding_integration_step does not exist` indicates database migration needed.

## Agent Startup Issues

If you encounter 'Claude Code agent failed' with database errors:

1. **This is a known infrastructure issue**: The agent startup process may fail due to backend service problems
2. **Database schema mismatch**: The error `column users.onboarding_integration_step does not exist` indicates the database schema is out of sync
3. **Contact infrastructure team**: Report the issue or try again later - this is typically a transient issue
4. **No workaround available**: This error prevents the agent from performing any repository operations until resolved

This is not a code issue - it requires infrastructure-level intervention.

## Fallback Options

If agent startup fails:
- Use manual git commands instead of agent automation
- Perform tasks step-by-step with verification at each stage

## Database Issues

If you encounter database errors like 'column users.onboarding_integration_step does not exist':
1. This indicates a schema mismatch in the agent system
2. Report this error to system administrators
3. This is not a repository-specific issue but an agent platform issue
4. Try using a different agent or manual git commands as fallback

## Agent Startup Requirements

Before beginning work, ensure:

1. **Database schema is properly initialized**: Verify the database has been set up correctly before executing queries
2. **All required columns exist in the users table**: Check that expected columns are present before running operations that depend on them
3. **Handle missing column errors gracefully**: If encountering `column users.onboarding_integration_step does not exist` error, contact system administrator rather than attempting to create or modify the schema
4. **Graceful degradation for database issues**: Agent should handle database connection issues gracefully rather than failing completely - log the error and notify the user instead of crashing

**Common Issue**: Agents fail completely when encountering database schema mismatches. Always verify schema compatibility before proceeding with database operations.

## GitHub API Rate Limits

**Before starting any GitHub operations:**
1. **Check rate limit status**: `curl -H "Authorization: token $GITHUB_TOKEN" https://api.github.com/rate_limit`
2. **If rate limited**, wait until reset time or use different authentication
3. **Ensure GITHUB_TOKEN is properly set** and has sufficient permissions
4. **Consider using GitHub CLI** (`gh`) which handles rate limiting better

**Common error**: `HTTP 403: API rate limit exceeded` means you need to wait or use different credentials.

## Known Issues

If you encounter database errors like `column users.onboarding_integration_step does not exist`, this is a system-level issue. Contact the development team as this prevents agent execution.

## Known Infrastructure Issues

**Database Schema Errors:**

If you encounter `column users.onboarding_integration_step does not exist` or similar database column errors:

1. **This is a database migration/schema issue**
2. **Cannot be fixed at the agent level**
3. **Contact infrastructure team or system administrator**
4. **Do not attempt database migrations or schema changes**
5. **Wait for infrastructure team to resolve**

## Error Handling Best Practices

**When encountering errors:**

1. **Explain what operation was being attempted** - Provide context about the task and its purpose
2. **Provide the full error message and context** - Include stack traces, error codes, and relevant logs
3. **Suggest possible causes and solutions** - Analyze the error and offer actionable next steps
4. **Offer alternative approaches if the primary method fails** - Have fallback strategies ready

**For database errors:**

- **Check if you're connected to the correct database** - Verify connection strings and credentials
- **Verify table schema matches expectations** - Confirm required columns and tables exist
- **Suggest running migrations if columns are missing** - Guide users to proper schema setup procedures
