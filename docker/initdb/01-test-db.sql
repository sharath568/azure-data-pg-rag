-- Runs once, the first time the container starts with an empty volume.
-- A separate database for the integration tests, which drop and recreate tables.
CREATE DATABASE pgrag_test;
