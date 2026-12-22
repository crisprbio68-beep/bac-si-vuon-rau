-- Dán toàn bộ vào Supabase > SQL Editor > Run (chạy một lần)
-- Bảng thông tin ảnh: người dùng ẩn danh chỉ được THÊM, không được xem/sửa/xóa
create table if not exists public.photos (
  id uuid primary key default gen_random_uuid(),
  created_at timestamptz not null default now(),
  path text not null check (char_length(path) <= 120),
  truth text check (char_length(truth) <= 60),
  note text check (char_length(note) <= 200),
  ai jsonb,
  app_version text check (char_length(app_version) <= 20)
);
alter table public.photos enable row level security;
drop policy if exists "anon insert photos" on public.photos;
create policy "anon insert photos" on public.photos for insert to anon with check (true);

-- Kho ảnh riêng tư: tối đa 1 MB mỗi ảnh, chỉ ảnh JPEG
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('photos', 'photos', false, 1048576, array['image/jpeg'])
on conflict (id) do nothing;
drop policy if exists "anon upload photos" on storage.objects;
create policy "anon upload photos" on storage.objects for insert to anon
  with check (bucket_id = 'photos');
