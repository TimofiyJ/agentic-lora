"""Postgres job queue (``FOR UPDATE SKIP LOCKED``) and the worker loop.

Later phases register handlers with :func:`lorahouse.worker.registry.handler`
in a module listed in :data:`lorahouse.worker.registry.HANDLER_MODULES`.
"""
