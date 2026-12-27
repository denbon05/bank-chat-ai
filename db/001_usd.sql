-- A database made while the bank's money was in rubles. The amounts themselves are demo data:
-- `make seed` loads the new ones.
alter table accounts alter column currency set default 'USD';
alter table commission_rules add column if not exists amount numeric(10,2);
alter table commission_rules drop column if exists amount_rub;
