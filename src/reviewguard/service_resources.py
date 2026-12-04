"""Resources owned by the service entry points."""

from collections.abc import Callable
from dataclasses import dataclass

from celery import Celery
from fastapi import FastAPI


@dataclass(frozen=True)
class ServiceResources:
    api: FastAPI
    celery: Celery
    migrate: Callable[[], None]
    dispatch_one: Callable[[], bool]
