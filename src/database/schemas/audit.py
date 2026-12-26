from sqlalchemy import DDL, FromClause, Table, event

# Transaction-local Postgres setting holding the ID of the Admin making changes.
# Set it with database._audit.set_audit_admin before flushing an update.
AUDIT_ADMIN_SETTING = "app.admin_id"

# Shared trigger function: stamps every UPDATE with the time, the database role, and
# the Admin from AUDIT_ADMIN_SETTING (NULL when not set, e.g. psql or scripts). Runs
# in Postgres, so changes made outside the API are recorded too, and they can never
# keep a previous Admin's ID in updated_by.
# current_setting(..., true) returns NULL if the setting was never set on this
# connection, and '' if it was set in an earlier transaction, hence the NULLIF.
_AUDIT_FUNCTION = DDL(
    f"""
    CREATE OR REPLACE FUNCTION set_update_audit_columns() RETURNS trigger AS $$
    BEGIN
        NEW.updated_at := now();
        NEW.updated_by_role := current_user;
        NEW.updated_by := NULLIF(current_setting('{AUDIT_ADMIN_SETTING}', true), '')::uuid;
        RETURN NEW;
    END;
    $$ LANGUAGE plpgsql;
    """
)


def attach_update_audit_trigger(table: FromClause) -> None:
    """Adds a BEFORE UPDATE trigger that maintains `updated_at`, `updated_by_role`
    and `updated_by` (UUID).

    Pass a mapped class's `__table__`. The table must have all three columns. Runs
    only when `create_all` creates the table, so tables that already exist need the
    trigger added by hand.
    """
    # DeclarativeBase types __table__ as FromClause; for a mapped class it is a Table.
    if not isinstance(table, Table):
        raise TypeError(f"Expected a Table, got {type(table).__name__}")
    name = table.name
    event.listen(table, "after_create", _AUDIT_FUNCTION)
    event.listen(
        table,
        "after_create",
        DDL(
            f"CREATE TRIGGER trg_{name}_update_audit "
            f"BEFORE UPDATE ON {name} "
            "FOR EACH ROW EXECUTE FUNCTION set_update_audit_columns();"
        ),
    )
