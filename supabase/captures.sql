-- Capture log and dataset collection for the fabric inspection app.
-- Run once in Supabase > SQL Editor. Safe to re-run; it never deletes captures.
--
-- Visitors (the public anon key) can add captures but can't read any back.
-- They can still add fake ones, so check images and labels before training.
-- tools/sync_from_supabase.py reads them with a secret key instead.

begin;

-- 1. Table schema
create table if not exists public.captures (
  id            uuid        primary key default gen_random_uuid(),
  captured_at   timestamptz not null,                -- browser clock at capture
  received_at   timestamptz not null default now(),  -- server clock at insert
  session_id    uuid        not null,                -- new per page load / Clear
  device_id     uuid        not null,                -- stable per browser (localStorage)
  verdict       text        not null check (verdict in ('defect', 'pass', 'uncertain')),
  class_name    text        not null check (char_length(class_name) between 1 and 64),
  confidence    real        not null check (confidence between 0 and 1),
  probabilities jsonb       not null check (
    jsonb_typeof(probabilities) = 'object'
    and pg_column_size(probabilities) < 2048
  ),
  threshold     real        check (threshold between 0 and 1),
  model         text        check (char_length(model) <= 64),
  image_path    text        check (char_length(image_path) <= 256)
);

-- Ensure image_path exists if table was created earlier
alter table public.captures add column if not exists image_path text check (char_length(image_path) <= 256);

-- What the operator says the cloth really is ("Cloth is" picker in the app).
-- class_name is only the model's guess; retraining learns from true_class.
alter table public.captures add column if not exists true_class text check (
  true_class in ('defect_free', 'hole', 'horizontal', 'lines', 'stain', 'verticle')
);

-- 'uncertain' = the app said "Not sure". Tables created earlier only allow
-- defect/pass and reject those captures, so replace the check.
alter table public.captures drop constraint if exists captures_verdict_check;
alter table public.captures add constraint captures_verdict_check
  check (verdict in ('defect', 'pass', 'uncertain'));

create index if not exists captures_session_idx on public.captures (session_id, captured_at);
create index if not exists captures_device_idx  on public.captures (device_id, captured_at);

-- Row Level Security
alter table public.captures enable row level security;

drop policy if exists "anon can insert captures" on public.captures;
create policy "anon can insert captures"
  on public.captures
  for insert
  to anon
  with check (
    class_name in ('defect_free', 'hole', 'horizontal', 'lines', 'stain', 'verticle')
    -- Same pattern as the storage policy below and IMAGE_PATH in the sync tool.
    and (
      image_path is null
      or image_path ~ '^[0-9a-f-]{36}/[0-9a-f-]{36}_[0-9]{1,16}_[a-z_]{1,32}\.jpg$'
    )
  );

-- Older versions of this file let anyone read every row.
drop policy if exists "anon can select captures" on public.captures;

revoke all on public.captures from public, anon, authenticated;
grant insert on public.captures to anon;
grant select on public.captures to service_role;  -- the sync tool's secret key

-- 2. Storage Bucket for fabric capture images
-- Private, JPEG only, 1 MB each (the app's 256x256 images are far smaller).
-- The type is whatever the uploader claims; the sync tool checks the contents.
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('fabric-captures', 'fabric-captures', false, 1048576, array['image/jpeg'])
on conflict (id) do update set
  public = excluded.public,
  file_size_limit = excluded.file_size_limit,
  allowed_mime_types = excluded.allowed_mime_types;

-- Visitors can upload new images (named as the app names them), but can't
-- view, list, replace or delete any.
drop policy if exists "anon can upload captures" on storage.objects;
create policy "anon can upload captures"
  on storage.objects
  for insert
  to anon
  with check (
    bucket_id = 'fabric-captures'
    and name ~ '^[0-9a-f-]{36}/[0-9a-f-]{36}_[0-9]{1,16}_[a-z_]{1,32}\.jpg$'
  );

-- Older versions of this file let anyone view the images.
drop policy if exists "public can view captures" on storage.objects;

commit;

-- 3. Check the result. The first five columns should be true. other_policies_to_check
-- lists any policies this file didn't create; it should be empty. If it isn't,
-- check whether they let the public read captures or images.
select
  not has_table_privilege('anon', 'public.captures', 'select')
    and not has_table_privilege('authenticated', 'public.captures', 'select') as records_private,
  has_table_privilege('anon', 'public.captures', 'insert')       as app_can_save,
  has_table_privilege('service_role', 'public.captures', 'select') as sync_can_read,
  (select not public from storage.buckets where id = 'fabric-captures') as images_private,
  (select pg_get_constraintdef(oid) like '%uncertain%' from pg_constraint
    where conrelid = 'public.captures'::regclass
      and conname = 'captures_verdict_check')                    as not_sure_allowed,
  (select string_agg(tablename || ': ' || policyname, ', ') from pg_policies
    where ((schemaname = 'storage' and tablename = 'objects')
        or (schemaname = 'public' and tablename = 'captures'))
      and policyname not in ('anon can insert captures', 'anon can upload captures'))
                                                                 as other_policies_to_check;
