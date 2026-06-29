// ============================================================
// Graph-Grounded RAG Platform — Schema (constraints + indexes)
// Run once before seeding. Safe to re-run (IF NOT EXISTS).
// ============================================================

// --- Uniqueness constraints (also create backing indexes) ---
CREATE CONSTRAINT supplier_id IF NOT EXISTS
FOR (s:Supplier) REQUIRE s.id IS UNIQUE;

CREATE CONSTRAINT product_id IF NOT EXISTS
FOR (p:Product) REQUIRE p.id IS UNIQUE;

CREATE CONSTRAINT component_id IF NOT EXISTS
FOR (c:Component) REQUIRE c.id IS UNIQUE;

CREATE CONSTRAINT contract_id IF NOT EXISTS
FOR (c:Contract) REQUIRE c.id IS UNIQUE;

CREATE CONSTRAINT customer_id IF NOT EXISTS
FOR (k:Customer) REQUIRE k.id IS UNIQUE;

CREATE CONSTRAINT facility_id IF NOT EXISTS
FOR (f:Facility) REQUIRE f.id IS UNIQUE;

CREATE CONSTRAINT term_name IF NOT EXISTS
FOR (t:BusinessTerm) REQUIRE t.name IS UNIQUE;

// --- Lookup indexes used by the retriever ---
CREATE INDEX supplier_country IF NOT EXISTS FOR (s:Supplier) ON (s.country);
CREATE INDEX contract_risk     IF NOT EXISTS FOR (c:Contract) ON (c.risk);
