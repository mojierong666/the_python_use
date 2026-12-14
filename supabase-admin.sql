-- ============================================================
--  管理用 SQL：建列 + 记录「被查看次数」+ 查看全部留言
--  用法：Supabase 控制台 → SQL Editor，整段或分段执行都行，可重复执行。
--  这里的语句以 postgres 身份运行，会绕过 RLS，所以能看到全部数据；
--  页面走 anon key，仍然只能看到 recipient + secret 对上的那几条。
-- ============================================================


-- ---------- 1. 需要的列（没有就加，已经有就跳过）----------
alter table public.messages add column if not exists unlock_at      timestamptz;
alter table public.messages add column if not exists view_count     integer not null default 0;
alter table public.messages add column if not exists last_viewed_at timestamptz;


-- ---------- 2. 记一次查看 ----------
-- 页面每次成功“查看”后会调用它，把这些留言的 view_count +1。
-- 用 security definer，所以不需要给 anon 开 UPDATE 权限（否则别人就能改正文了）。
create or replace function public.mb_touch(p_ids bigint[])
returns void
language sql
security definer
set search_path = public
as $$
  update public.messages m
     set view_count     = m.view_count + 1,
         last_viewed_at = now()
   where m.id = any(p_ids);
$$;

revoke all on function public.mb_touch(bigint[]) from public;
grant execute on function public.mb_touch(bigint[]) to anon, authenticated;


-- ---------- 3. 查看全部留言 ----------
select
  id,
  sender                            as "发件人",
  recipient                         as "收件人",
  case when unlock_at is not null and unlock_at > now()
       then '未到时间' else '可见' end as "状态",
  unlock_at                         as "最早可看",
  view_count                        as "被查看次数",
  last_viewed_at                    as "最近被查看",
  created_at                        as "发送时间",
  left(content, 60)                 as "内容预览"
from public.messages
order by created_at desc;

-- 想看完整正文：把上面的 left(content, 60) 换成 content 即可。
-- 想连密钥一起看（等于能替人查看）：再加一列 secret。


-- ---------- 4. 按收件人汇总：谁被查得最多 ----------
select
  recipient               as "收件人",
  count(*)                as "留言数",
  sum(view_count)         as "被查看次数合计",
  max(last_viewed_at)     as "最近被查看",
  max(created_at)         as "最新一条"
from public.messages
group by recipient
order by sum(view_count) desc, count(*) desc;


-- ---------- 5. 单条排行 ----------
select
  id,
  sender          as "发件人",
  recipient       as "收件人",
  view_count      as "被查看次数",
  last_viewed_at  as "最近被查看",
  created_at      as "发送时间",
  left(content, 40) as "预览"
from public.messages
order by view_count desc, last_viewed_at desc nulls last
limit 30;


-- ---------- 6. 总览 ----------
select
  count(*)                                    as "留言总数",
  count(distinct recipient)                   as "收件人数",
  coalesce(sum(view_count), 0)                as "被查看总次数",
  count(*) filter (where unlock_at is not null and unlock_at > now()) as "还没到时间"
from public.messages;


-- ---------- 7. 还没到时间的 ----------
select
  sender      as "发件人",
  recipient   as "收件人",
  unlock_at   as "最早可看",
  created_at  as "发送时间"
from public.messages
where unlock_at is not null and unlock_at > now()
order by unlock_at;


-- ---------- 8. 某个人收到的全部（把 '小鹿' 换成你要查的用户名）----------
select
  sender          as "发件人",
  content         as "内容",
  view_count      as "被查看次数",
  last_viewed_at  as "最近被查看",
  unlock_at       as "最早可看",
  created_at      as "发送时间"
from public.messages
where recipient = '小鹿'
order by created_at desc;


-- ---------- 9. 一条都没被看过的 ----------
select
  sender      as "发件人",
  recipient   as "收件人",
  created_at  as "发送时间",
  left(content, 40) as "预览"
from public.messages
where coalesce(view_count, 0) = 0
order by created_at desc;


-- ============================================================
--  口径说明
--  1) “被查看次数”= 收件人每成功查看一次，列表里每条 +1。
--     同一条反复看会累加，所以它是“被查看次数”，不是“被几个人看过”。
--     要按人去重，需要另建一张 message_views 表记 (message_id, 访客标识)。
--  2) 计数从部署这一版之日起算，之前的留言都是 0。
--  3) 如果暂时不想让页面自动上报，把 index.html 里 mbReportViews 的调用去掉即可。
-- ============================================================