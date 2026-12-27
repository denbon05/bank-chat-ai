-- A database from before the bank's money was US dollars in whole cents. The amounts themselves
-- are demo data: `make seed` loads the new ones.
alter table accounts
    alter column currency set default 'USD',
    drop column if exists balance,
    add column if not exists balance_cents bigint not null default 0;
alter table card_limits
    drop column if exists daily_limit,
    drop column if exists monthly_limit,
    add column if not exists daily_limit_cents bigint not null default 0,
    add column if not exists monthly_limit_cents bigint not null default 0;
alter table transactions
    drop column if exists amount,
    add column if not exists amount_cents bigint not null default 0;
alter table commission_rules
    drop column if exists amount_rub,
    drop column if exists amount,
    add column if not exists amount_cents bigint;
-- The zeros were for the rows already there: a new row without its amount is an error.
alter table card_limits
    alter column daily_limit_cents drop default,
    alter column monthly_limit_cents drop default;
alter table transactions
    alter column amount_cents drop default;
