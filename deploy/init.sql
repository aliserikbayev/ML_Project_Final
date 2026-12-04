CREATE ROLE dashboard_reader LOGIN PASSWORD 'reader_local_demo';
GRANT CONNECT ON DATABASE wells TO dashboard_reader;
GRANT USAGE ON SCHEMA public TO dashboard_reader;
ALTER DEFAULT PRIVILEGES FOR ROLE monitor IN SCHEMA public
    GRANT SELECT ON TABLES TO dashboard_reader;
