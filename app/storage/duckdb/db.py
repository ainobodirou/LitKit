import duckdb
from app.storage.duckdb.schema import create_schema

class DuckDBDatabase :
    def __init__(
            self,
            *,
            path: str,    
    ) -> None: 
        self.path = path
        self.conn = duckdb.connect(path)
        try:
            create_schema(conn=self.conn)
        except BaseException:
            self.conn.close()
            raise

    def close(self) -> None:
        self.conn.close()
