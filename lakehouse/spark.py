"""Builds the one SparkSession every stage uses: Spark on this machine + an Iceberg catalog named `lake`.

Nothing here is specific to a laptop except `master("local[*]")` and the warehouse path. Point the
warehouse at `s3a://bucket/warehouse` and the master at a cluster, and the same stages run in the cloud.
"""
import hashlib
import os
import platform
import sys
import urllib.request

from pyspark.sql import SparkSession

from lakehouse import config

# Spark's Hadoop layer needs two native helpers on Windows. These are community builds
# (github.com/cdarlint/winutils, Hadoop 3.3.6), pinned by SHA-256 so a changed file is refused.
_WINUTILS = "https://raw.githubusercontent.com/cdarlint/winutils/master/hadoop-3.3.6/bin/"
_WINUTILS_SHA256 = {
    "winutils.exe": "496a591eb1e67df2a620f710d529ba6ddfe1c19149e6647cc4e320bb0efd8553",
    "hadoop.dll": "d7ab36a68518748cef142be2da5069b4c763c2cd764c1d2e6ac48c7200405be3",
}


def _prepare_windows():
    home = config.ROOT / ".hadoop"
    (home / "bin").mkdir(parents=True, exist_ok=True)
    for name, sha in _WINUTILS_SHA256.items():
        path = home / "bin" / name
        if not path.exists():
            urllib.request.urlretrieve(_WINUTILS + name, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            path.unlink()
            raise RuntimeError(f"{name}: checksum mismatch, file removed")
    os.environ["HADOOP_HOME"] = str(home)
    os.environ["PATH"] = str(home / "bin") + os.pathsep + os.environ["PATH"]


def get_spark(app="approx-olap-lakehouse"):
    if platform.system() == "Windows":
        _prepare_windows()
    # Spark's Python workers must use this interpreter and be able to import `lakehouse`.
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYTHONPATH"] = str(config.ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")

    log_conf = (config.ROOT / "conf" / "log4j2.properties").as_uri()
    spark = (
        SparkSession.builder.master("local[*]").appName(app)
        .config("spark.jars.packages", config.ICEBERG_PACKAGE)
        .config("spark.sql.extensions", "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
        .config("spark.sql.catalog.lake", "org.apache.iceberg.spark.SparkCatalog")
        .config("spark.sql.catalog.lake.type", "hadoop")
        .config("spark.sql.catalog.lake.warehouse", config.WAREHOUSE.as_uri())
        .config("spark.sql.session.timeZone", "UTC")   # review times are UTC midnights; keep them so
        .config("spark.sql.shuffle.partitions", "8")   # 568k rows: 200 default partitions is pure overhead
        .config("spark.driver.memory", "3g")
        .config("spark.driver.extraJavaOptions", f"-Dlog4j2.configurationFile={log_conf}")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    return spark
