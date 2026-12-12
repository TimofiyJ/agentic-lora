"""Initial schema: vector extension, every spec §5 table, audit_log guard.

Revision ID: 0001
Revises: 
Create Date: 2026-12-10 21:49:53.662725
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = '0001'
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# array_to_string is only STABLE; generated columns need an IMMUTABLE wrapper.
ARRAY_TO_STRING_FN = """
CREATE OR REPLACE FUNCTION lh_immutable_array_to_string(text[], text) RETURNS text
LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$ SELECT coalesce(array_to_string($1, $2), '') $$
"""

# audit_log is append-only; set lorahouse.audit_maintenance=on to run retention deletes.
AUDIT_GUARD_FN = """
CREATE OR REPLACE FUNCTION lh_audit_log_append_only() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  IF current_setting('lorahouse.audit_maintenance', true) = 'on' THEN
    RETURN COALESCE(OLD, NEW);
  END IF;
  RAISE EXCEPTION 'audit_log is append-only' USING ERRCODE = 'insufficient_privilege';
END $$
"""

AUDIT_GUARD_TRIGGER = """
CREATE TRIGGER audit_log_append_only BEFORE UPDATE OR DELETE ON audit_log
FOR EACH ROW EXECUTE FUNCTION lh_audit_log_append_only()
"""


def upgrade() -> None:
    """Apply this revision."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(ARRAY_TO_STRING_FN)
    op.create_table('jobs',
    sa.Column('id', sa.Uuid(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('kind', sa.Text(), nullable=False),
    sa.Column('payload', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('status', sa.Enum('queued', 'running', 'succeeded', 'failed', name='status', native_enum=False, create_constraint=True, length=32), server_default='queued', nullable=False),
    sa.Column('attempts', sa.Integer(), server_default='0', nullable=False),
    sa.Column('max_attempts', sa.Integer(), server_default='3', nullable=False),
    sa.Column('run_after', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('locked_until', sa.DateTime(timezone=True), nullable=True),
    sa.Column('locked_by', sa.Text(), nullable=True),
    sa.Column('last_error', sa.Text(), nullable=True),
    sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_jobs'))
    )
    op.create_index('ix_jobs_status_run_after', 'jobs', ['status', 'run_after'], unique=False)
    op.create_table('users',
    sa.Column('id', sa.Uuid(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('hf_user_id', sa.Text(), nullable=False),
    sa.Column('hf_username', sa.Text(), nullable=False),
    sa.Column('display_name', sa.Text(), nullable=True),
    sa.Column('avatar_url', sa.Text(), nullable=True),
    sa.Column('email', sa.Text(), nullable=True),
    sa.Column('role', sa.Enum('user', 'curator', 'admin', name='role', native_enum=False, create_constraint=True, length=32), server_default='user', nullable=False),
    sa.Column('trusted_publisher', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('hf_orgs', postgresql.ARRAY(sa.Text()), server_default='{}', nullable=False),
    sa.Column('hf_token_enc', sa.LargeBinary(), nullable=True),
    sa.Column('hf_refresh_token_enc', sa.LargeBinary(), nullable=True),
    sa.Column('hf_token_expires_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('hf_token_scopes', postgresql.ARRAY(sa.Text()), nullable=True),
    sa.Column('enc_key_id', sa.SmallInteger(), nullable=True),
    sa.Column('last_login_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('disabled_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_users')),
    sa.UniqueConstraint('hf_user_id', name=op.f('uq_users_hf_user_id')),
    sa.UniqueConstraint('hf_username', name=op.f('uq_users_hf_username'))
    )
    op.create_table('adapters',
    sa.Column('id', sa.Uuid(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('namespace', sa.Text(), nullable=False),
    sa.Column('name', sa.Text(), nullable=False),
    sa.Column('owner_id', sa.Uuid(), nullable=False),
    sa.Column('status', sa.Enum('pending_review', 'listed', 'unlisted', 'rejected', name='status', native_enum=False, create_constraint=True, length=32), server_default='pending_review', nullable=False),
    sa.Column('description', sa.Text(), nullable=False),
    sa.Column('base_model', sa.Text(), nullable=False),
    sa.Column('task', sa.Text(), nullable=False),
    sa.Column('domains', postgresql.ARRAY(sa.Text()), nullable=False),
    sa.Column('tags', postgresql.ARRAY(sa.Text()), server_default='{}', nullable=False),
    sa.Column('languages', postgresql.ARRAY(sa.Text()), server_default='{en}', nullable=False),
    sa.Column('license', sa.Text(), nullable=False),
    sa.Column('license_commercial', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('license_derivatives', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('license_attribution', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('upstream_author', sa.Text(), nullable=True),
    sa.Column('paper_url', sa.Text(), nullable=True),
    sa.Column('training_datasets', postgresql.ARRAY(sa.Text()), server_default='{}', nullable=False),
    sa.Column('training_method', sa.Enum('sft', 'dpo', 'grpo', 'other', name='training_method', native_enum=False, create_constraint=True, length=32), nullable=True),
    sa.Column('card_capability_summary', sa.Text(), nullable=False),
    sa.Column('card_use_when', postgresql.ARRAY(sa.Text()), nullable=False),
    sa.Column('card_avoid_when', postgresql.ARRAY(sa.Text()), nullable=False),
    sa.Column('card_example_inputs', postgresql.ARRAY(sa.Text()), nullable=False),
    sa.Column('card_output_format', sa.Text(), nullable=False),
    sa.Column('card_invocation_mode', sa.Enum('chat', 'completion', name='card_invocation_mode', native_enum=False, create_constraint=True, length=32), server_default='chat', nullable=False),
    sa.Column('card_prompt_template', sa.Text(), nullable=True),
    sa.Column('card_system_prompt', sa.Text(), nullable=True),
    sa.Column('card_revision', sa.Integer(), server_default='1', nullable=False),
    sa.Column('embedding', Vector(384), nullable=True),
    sa.Column('search_tsv', postgresql.TSVECTOR(), sa.Computed("setweight(to_tsvector('english'::regconfig, coalesce(name, '')), 'A') || setweight(to_tsvector('english'::regconfig, coalesce(card_capability_summary, '')), 'B') || setweight(to_tsvector('english'::regconfig, coalesce(description, '')), 'C') || setweight(to_tsvector('english'::regconfig, lh_immutable_array_to_string(tags, ' ')), 'C')", persisted=True), nullable=False),
    sa.Column('injection_flags', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('latest_version_id', sa.Uuid(), nullable=True),
    sa.Column('unlisted_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('unlisted_by', sa.Uuid(), nullable=True),
    sa.Column('unlist_reason', sa.String(length=500), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("name ~ '^[a-z0-9][a-z0-9-]{1,62}$'", name=op.f('ck_adapters_name_format')),
    sa.CheckConstraint('cardinality(domains) BETWEEN 1 AND 3', name=op.f('ck_adapters_domains_count')),
    sa.CheckConstraint('cardinality(tags) <= 10', name=op.f('ck_adapters_tags_count')),
    sa.ForeignKeyConstraint(['owner_id'], ['users.id'], name=op.f('fk_adapters_owner_id_users')),
    sa.ForeignKeyConstraint(['unlisted_by'], ['users.id'], name=op.f('fk_adapters_unlisted_by_users')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_adapters')),
    sa.UniqueConstraint('namespace', 'name', name=op.f('uq_adapters_namespace_name'))
    )
    op.create_index('ix_adapters_domains', 'adapters', ['domains'], unique=False, postgresql_using='gin')
    op.create_index('ix_adapters_embedding_hnsw', 'adapters', ['embedding'], unique=False, postgresql_using='hnsw', postgresql_with={'m': 16, 'ef_construction': 64}, postgresql_ops={'embedding': 'vector_cosine_ops'})
    op.create_index(op.f('ix_adapters_owner_id'), 'adapters', ['owner_id'], unique=False)
    op.create_index('ix_adapters_search_tsv', 'adapters', ['search_tsv'], unique=False, postgresql_using='gin')
    op.create_index('ix_adapters_status_base_model_task', 'adapters', ['status', 'base_model', 'task'], unique=False)
    op.create_index('ix_adapters_tags', 'adapters', ['tags'], unique=False, postgresql_using='gin')
    op.create_table('api_keys',
    sa.Column('id', sa.Uuid(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('user_id', sa.Uuid(), nullable=False),
    sa.Column('name', sa.String(length=64), nullable=False),
    sa.Column('prefix', sa.CHAR(length=8), nullable=False),
    sa.Column('key_hash', sa.LargeBinary(), nullable=False),
    sa.Column('scopes', postgresql.ARRAY(sa.Text()), nullable=False),
    sa.Column('profile_ids', postgresql.ARRAY(sa.UUID()), nullable=True),
    sa.Column('expires_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('last_used_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('revoked_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("scopes <@ ARRAY['read','pull','write','delete']::text[]", name=op.f('ck_api_keys_scopes_known')),
    sa.CheckConstraint('cardinality(scopes) > 0', name=op.f('ck_api_keys_scopes_nonempty')),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], name=op.f('fk_api_keys_user_id_users'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_api_keys')),
    sa.UniqueConstraint('prefix', name=op.f('uq_api_keys_prefix'))
    )
    op.create_index(op.f('ix_api_keys_user_id'), 'api_keys', ['user_id'], unique=False)
    op.create_table('pools',
    sa.Column('id', sa.Uuid(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('namespace', sa.Text(), nullable=False),
    sa.Column('name', sa.Text(), nullable=False),
    sa.Column('owner_id', sa.Uuid(), nullable=False),
    sa.Column('description', sa.String(length=1000), nullable=False),
    sa.Column('base_model', sa.Text(), nullable=False),
    sa.Column('visibility', sa.Enum('public', 'private', name='visibility', native_enum=False, create_constraint=True, length=32), server_default='public', nullable=False),
    sa.Column('status', sa.Enum('active', 'archived', name='status', native_enum=False, create_constraint=True, length=32), server_default='active', nullable=False),
    sa.Column('revision', sa.Integer(), server_default='1', nullable=False),
    sa.Column('has_unlisted_members', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("name ~ '^[a-z0-9][a-z0-9-]{1,62}$'", name=op.f('ck_pools_name_format')),
    sa.ForeignKeyConstraint(['owner_id'], ['users.id'], name=op.f('fk_pools_owner_id_users')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_pools')),
    sa.UniqueConstraint('namespace', 'name', name=op.f('uq_pools_namespace_name'))
    )
    op.create_index('ix_pools_base_model_status', 'pools', ['base_model', 'status'], unique=False)
    op.create_index(op.f('ix_pools_owner_id'), 'pools', ['owner_id'], unique=False)
    op.create_table('server_profiles',
    sa.Column('id', sa.Uuid(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('owner_id', sa.Uuid(), nullable=False),
    sa.Column('name', sa.String(length=64), nullable=False),
    sa.Column('engine', sa.Enum('vllm', name='engine', native_enum=False, create_constraint=True, length=32), server_default='vllm', nullable=False),
    sa.Column('engine_version', sa.Text(), nullable=True),
    sa.Column('base_model', sa.Text(), nullable=False),
    sa.Column('base_revision', sa.Text(), nullable=True),
    sa.Column('max_lora_rank', sa.Integer(), nullable=False),
    sa.Column('max_loras', sa.Integer(), nullable=False),
    sa.Column('supported_target_modules', postgresql.ARRAY(sa.Text()), server_default='{}', nullable=False),
    sa.Column('max_adapter_bytes', sa.BigInteger(), nullable=True),
    sa.Column('controller_url', sa.Text(), nullable=False),
    sa.Column('runner_adapters_dir', sa.Text(), nullable=False),
    sa.Column('vllm_adapters_dir', sa.Text(), nullable=False),
    sa.Column('adapters_yaml_path', sa.Text(), nullable=False),
    sa.Column('runner_last_seen_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint('max_lora_rank IN (8, 16, 32, 64, 128, 256, 320, 512)', name=op.f('ck_server_profiles_max_lora_rank_allowed')),
    sa.CheckConstraint('max_loras >= 1', name=op.f('ck_server_profiles_max_loras_positive')),
    sa.ForeignKeyConstraint(['owner_id'], ['users.id'], name=op.f('fk_server_profiles_owner_id_users')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_server_profiles'))
    )
    op.create_index(op.f('ix_server_profiles_owner_id'), 'server_profiles', ['owner_id'], unique=False)
    op.create_table('upload_sessions',
    sa.Column('id', sa.Uuid(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('user_id', sa.Uuid(), nullable=False),
    sa.Column('target_repo', sa.Text(), nullable=False),
    sa.Column('subfolder', sa.Text(), nullable=True),
    sa.Column('private', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('files', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'[]'::jsonb"), nullable=False),
    sa.Column('status', sa.Enum('open', 'completing', 'completed', 'aborted', 'expired', name='status', native_enum=False, create_constraint=True, length=32), server_default='open', nullable=False),
    sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], name=op.f('fk_upload_sessions_user_id_users')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_upload_sessions'))
    )
    op.create_index(op.f('ix_upload_sessions_user_id'), 'upload_sessions', ['user_id'], unique=False)
    op.create_table('adapter_versions',
    sa.Column('id', sa.Uuid(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('adapter_id', sa.Uuid(), nullable=False),
    sa.Column('version', sa.Integer(), nullable=False),
    sa.Column('status', sa.Enum('validating', 'valid', 'invalid', name='status', native_enum=False, create_constraint=True, length=32), server_default='validating', nullable=False),
    sa.Column('ingest_source', sa.Enum('register', 'upload', name='ingest_source', native_enum=False, create_constraint=True, length=32), nullable=False),
    sa.Column('hf_repo_id', sa.Text(), nullable=False),
    sa.Column('requested_revision', sa.Text(), nullable=True),
    sa.Column('hf_revision', sa.CHAR(length=40), nullable=True),
    sa.Column('hf_subfolder', sa.String(length=200), nullable=True),
    sa.Column('peft_type', sa.Text(), nullable=True),
    sa.Column('r', sa.Integer(), nullable=True),
    sa.Column('lora_alpha', sa.Numeric(), nullable=True),
    sa.Column('target_modules', postgresql.ARRAY(sa.Text()), nullable=True),
    sa.Column('task_type', sa.Text(), nullable=True),
    sa.Column('base_model_name_or_path', sa.Text(), nullable=True),
    sa.Column('base_revision', sa.Text(), nullable=True),
    sa.Column('use_dora', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('use_rslora', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('bias', sa.Text(), nullable=True),
    sa.Column('modules_to_save', postgresql.ARRAY(sa.Text()), nullable=True),
    sa.Column('rank_pattern_present', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('alpha_pattern_present', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('safetensors_sha256', sa.CHAR(length=64), nullable=True),
    sa.Column('size_bytes', sa.BigInteger(), nullable=True),
    sa.Column('tensor_count', sa.Integer(), nullable=True),
    sa.Column('dtype', sa.Enum('F16', 'BF16', 'F32', name='dtype', native_enum=False, create_constraint=True, length=32), nullable=True),
    sa.Column('has_non_lora_tensors', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('config_json', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('validation_report', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'[]'::jsonb"), nullable=False),
    sa.Column('release_notes', sa.String(length=1000), nullable=True),
    sa.Column('created_by', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("hf_repo_id ~ '^[\\w.-]+/[\\w.-]+$'", name=op.f('ck_adapter_versions_hf_repo_id_format')),
    sa.CheckConstraint("hf_revision IS NULL OR hf_revision ~ '^[0-9a-f]{40}$'", name=op.f('ck_adapter_versions_hf_revision_sha')),
    sa.CheckConstraint("hf_subfolder IS NULL OR (left(hf_subfolder, 1) <> '/' AND position('..' in hf_subfolder) = 0)", name=op.f('ck_adapter_versions_hf_subfolder_safe')),
    sa.CheckConstraint("status <> 'valid' OR (hf_revision IS NOT NULL AND peft_type IS NOT NULL AND r IS NOT NULL AND lora_alpha IS NOT NULL AND target_modules IS NOT NULL AND base_model_name_or_path IS NOT NULL AND safetensors_sha256 IS NOT NULL AND size_bytes IS NOT NULL AND tensor_count IS NOT NULL AND dtype IS NOT NULL AND config_json IS NOT NULL)", name=op.f('ck_adapter_versions_valid_complete')),
    sa.ForeignKeyConstraint(['adapter_id'], ['adapters.id'], name=op.f('fk_adapter_versions_adapter_id_adapters')),
    sa.ForeignKeyConstraint(['created_by'], ['users.id'], name=op.f('fk_adapter_versions_created_by_users')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_adapter_versions')),
    sa.UniqueConstraint('adapter_id', 'version', name=op.f('uq_adapter_versions_adapter_id_version'))
    )
    op.create_index(op.f('ix_adapter_versions_adapter_id'), 'adapter_versions', ['adapter_id'], unique=False)
    op.create_index('uq_adapter_versions_artifact', 'adapter_versions', ['hf_repo_id', 'hf_revision', sa.literal_column("coalesce(hf_subfolder, '')")], unique=True)
    op.create_table('audit_log',
    sa.Column('id', sa.BigInteger(), sa.Identity(always=False), nullable=False),
    sa.Column('ts', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('actor_type', sa.Enum('human', 'agent', 'runner', 'system', name='actor_type', native_enum=False, create_constraint=True, length=32), nullable=False),
    sa.Column('actor_user_id', sa.Uuid(), nullable=True),
    sa.Column('actor_api_key_id', sa.Uuid(), nullable=True),
    sa.Column('action', sa.Text(), nullable=False),
    sa.Column('target_type', sa.Text(), nullable=True),
    sa.Column('target_id', sa.Text(), nullable=True),
    sa.Column('outcome', sa.Enum('ok', 'denied', 'error', name='outcome', native_enum=False, create_constraint=True, length=32), nullable=False),
    sa.Column('request_id', sa.Text(), nullable=True),
    sa.Column('ip', postgresql.INET(), nullable=True),
    sa.Column('user_agent', sa.Text(), nullable=True),
    sa.Column('details', postgresql.JSONB(astext_type=sa.Text()), server_default='{}', nullable=False),
    sa.ForeignKeyConstraint(['actor_api_key_id'], ['api_keys.id'], name=op.f('fk_audit_log_actor_api_key_id_api_keys')),
    sa.ForeignKeyConstraint(['actor_user_id'], ['users.id'], name=op.f('fk_audit_log_actor_user_id_users')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_audit_log'))
    )
    op.create_index('ix_audit_log_action_ts', 'audit_log', ['action', 'ts'], unique=False)
    op.create_index('ix_audit_log_actor_user_id_ts', 'audit_log', ['actor_user_id', 'ts'], unique=False)
    op.create_index('ix_audit_log_target', 'audit_log', ['target_type', 'target_id'], unique=False)
    op.create_index('ix_audit_log_ts', 'audit_log', ['ts'], unique=False)
    op.create_table('pull_jobs',
    sa.Column('id', sa.Uuid(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('pool_id', sa.Uuid(), nullable=False),
    sa.Column('pool_revision', sa.Integer(), nullable=False),
    sa.Column('server_profile_id', sa.Uuid(), nullable=False),
    sa.Column('action', sa.Enum('load', 'unload', name='action', native_enum=False, create_constraint=True, length=32), nullable=False),
    sa.Column('options', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('status', sa.Enum('queued', 'claimed', 'running', 'succeeded', 'partial', 'failed', 'expired', name='status', native_enum=False, create_constraint=True, length=32), server_default='queued', nullable=False),
    sa.Column('requested_by_user', sa.Uuid(), nullable=False),
    sa.Column('requested_by_key', sa.Uuid(), nullable=True),
    sa.Column('claimed_by_key', sa.Uuid(), nullable=True),
    sa.Column('events', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'[]'::jsonb"), nullable=False),
    sa.Column('result', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('error_code', sa.Text(), nullable=True),
    sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['claimed_by_key'], ['api_keys.id'], name=op.f('fk_pull_jobs_claimed_by_key_api_keys')),
    sa.ForeignKeyConstraint(['pool_id'], ['pools.id'], name=op.f('fk_pull_jobs_pool_id_pools')),
    sa.ForeignKeyConstraint(['requested_by_key'], ['api_keys.id'], name=op.f('fk_pull_jobs_requested_by_key_api_keys')),
    sa.ForeignKeyConstraint(['requested_by_user'], ['users.id'], name=op.f('fk_pull_jobs_requested_by_user_users')),
    sa.ForeignKeyConstraint(['server_profile_id'], ['server_profiles.id'], name=op.f('fk_pull_jobs_server_profile_id_server_profiles')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_pull_jobs'))
    )
    op.create_index(op.f('ix_pull_jobs_pool_id'), 'pull_jobs', ['pool_id'], unique=False)
    op.create_index('ix_pull_jobs_profile_status', 'pull_jobs', ['server_profile_id', 'status', 'created_at'], unique=False)
    op.create_table('eval_results',
    sa.Column('id', sa.Uuid(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('adapter_version_id', sa.Uuid(), nullable=False),
    sa.Column('task', sa.String(length=64), nullable=False),
    sa.Column('dataset', sa.String(length=128), nullable=False),
    sa.Column('dataset_split', sa.String(length=32), nullable=True),
    sa.Column('metric', sa.String(length=64), nullable=False),
    sa.Column('value', sa.Double(), nullable=False),
    sa.Column('higher_is_better', sa.Boolean(), nullable=False),
    sa.Column('value_min', sa.Double(), server_default='0', nullable=False),
    sa.Column('value_max', sa.Double(), server_default='1', nullable=False),
    sa.Column('base_value', sa.Double(), nullable=True),
    sa.Column('n_samples', sa.Integer(), nullable=True),
    sa.Column('harness', sa.String(length=64), nullable=True),
    sa.Column('evidence_url', sa.Text(), nullable=True),
    sa.Column('is_primary', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('source', sa.Enum('self_reported', name='source', native_enum=False, create_constraint=True, length=32), server_default='self_reported', nullable=False),
    sa.Column('created_by', sa.Uuid(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint('value BETWEEN value_min AND value_max', name=op.f('ck_eval_results_value_in_range')),
    sa.CheckConstraint('value_min < value_max', name=op.f('ck_eval_results_range_order')),
    sa.ForeignKeyConstraint(['adapter_version_id'], ['adapter_versions.id'], name=op.f('fk_eval_results_adapter_version_id_adapter_versions'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['created_by'], ['users.id'], name=op.f('fk_eval_results_created_by_users')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_eval_results'))
    )
    op.create_index(op.f('ix_eval_results_adapter_version_id'), 'eval_results', ['adapter_version_id'], unique=False)
    op.create_index('uq_eval_results_primary', 'eval_results', ['adapter_version_id'], unique=True, postgresql_where=sa.text('is_primary'))
    op.create_table('pool_members',
    sa.Column('pool_id', sa.Uuid(), nullable=False),
    sa.Column('alias', sa.Text(), nullable=False),
    sa.Column('adapter_version_id', sa.Uuid(), nullable=False),
    sa.Column('preload_priority', sa.Integer(), nullable=False),
    sa.Column('notes', sa.String(length=200), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("alias ~ '^[a-z][a-z0-9_]{0,47}$'", name=op.f('ck_pool_members_alias_format')),
    sa.ForeignKeyConstraint(['adapter_version_id'], ['adapter_versions.id'], name=op.f('fk_pool_members_adapter_version_id_adapter_versions')),
    sa.ForeignKeyConstraint(['pool_id'], ['pools.id'], name=op.f('fk_pool_members_pool_id_pools'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('pool_id', 'alias', name=op.f('pk_pool_members'))
    )
    op.create_index(op.f('ix_pool_members_adapter_version_id'), 'pool_members', ['adapter_version_id'], unique=False)
    op.create_foreign_key(
        op.f('fk_adapters_latest_version_id_adapter_versions'), 'adapters', 'adapter_versions',
        ['latest_version_id'], ['id'], ondelete='SET NULL',
    )
    op.execute(AUDIT_GUARD_FN)
    op.execute(AUDIT_GUARD_TRIGGER)


def downgrade() -> None:
    """Revert this revision."""
    op.execute("DROP TRIGGER IF EXISTS audit_log_append_only ON audit_log")
    op.execute("DROP FUNCTION IF EXISTS lh_audit_log_append_only()")
    op.drop_constraint(op.f('fk_adapters_latest_version_id_adapter_versions'), 'adapters', type_='foreignkey')
    op.drop_index(op.f('ix_pool_members_adapter_version_id'), table_name='pool_members')
    op.drop_table('pool_members')
    op.drop_index('uq_eval_results_primary', table_name='eval_results', postgresql_where=sa.text('is_primary'))
    op.drop_index(op.f('ix_eval_results_adapter_version_id'), table_name='eval_results')
    op.drop_table('eval_results')
    op.drop_index('ix_pull_jobs_profile_status', table_name='pull_jobs')
    op.drop_index(op.f('ix_pull_jobs_pool_id'), table_name='pull_jobs')
    op.drop_table('pull_jobs')
    op.drop_index('ix_audit_log_ts', table_name='audit_log')
    op.drop_index('ix_audit_log_target', table_name='audit_log')
    op.drop_index('ix_audit_log_actor_user_id_ts', table_name='audit_log')
    op.drop_index('ix_audit_log_action_ts', table_name='audit_log')
    op.drop_table('audit_log')
    op.drop_index('uq_adapter_versions_artifact', table_name='adapter_versions')
    op.drop_index(op.f('ix_adapter_versions_adapter_id'), table_name='adapter_versions')
    op.drop_table('adapter_versions')
    op.drop_index(op.f('ix_upload_sessions_user_id'), table_name='upload_sessions')
    op.drop_table('upload_sessions')
    op.drop_index(op.f('ix_server_profiles_owner_id'), table_name='server_profiles')
    op.drop_table('server_profiles')
    op.drop_index(op.f('ix_pools_owner_id'), table_name='pools')
    op.drop_index('ix_pools_base_model_status', table_name='pools')
    op.drop_table('pools')
    op.drop_index(op.f('ix_api_keys_user_id'), table_name='api_keys')
    op.drop_table('api_keys')
    op.drop_index('ix_adapters_tags', table_name='adapters', postgresql_using='gin')
    op.drop_index('ix_adapters_status_base_model_task', table_name='adapters')
    op.drop_index('ix_adapters_search_tsv', table_name='adapters', postgresql_using='gin')
    op.drop_index(op.f('ix_adapters_owner_id'), table_name='adapters')
    op.drop_index('ix_adapters_embedding_hnsw', table_name='adapters', postgresql_using='hnsw', postgresql_with={'m': 16, 'ef_construction': 64}, postgresql_ops={'embedding': 'vector_cosine_ops'})
    op.drop_index('ix_adapters_domains', table_name='adapters', postgresql_using='gin')
    op.drop_table('adapters')
    op.drop_table('users')
    op.drop_index('ix_jobs_status_run_after', table_name='jobs')
    op.drop_table('jobs')
    op.execute("DROP FUNCTION IF EXISTS lh_immutable_array_to_string(text[], text)")
