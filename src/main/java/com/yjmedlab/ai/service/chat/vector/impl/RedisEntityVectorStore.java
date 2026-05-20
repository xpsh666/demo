
package com.yjmedlab.ai.service.chat.vector.impl;

import cn.hutool.core.util.ObjectUtil;
import com.yjmedlab.ai.service.chat.dto.EntityVectorData;
import com.yjmedlab.ai.service.chat.dto.VectorSearchResult;
import com.yjmedlab.ai.service.chat.embed.BaseEmbedModelService;
import com.yjmedlab.ai.service.chat.factory.EmbeddingModelFactory;
import com.yjmedlab.ai.service.chat.vector.EntityVectorStoreService;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.redisson.api.RBatch;
import org.redisson.api.RMap;
import org.redisson.api.RSearch;
import org.redisson.api.RedissonClient;
import org.redisson.api.search.index.*;
import org.redisson.api.search.query.Document;
import org.redisson.api.search.query.QueryOptions;
import org.redisson.api.search.query.ReturnAttribute;
import org.redisson.api.search.query.SearchResult;
import org.redisson.client.codec.ByteArrayCodec;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.data.redis.connection.RedisConnectionFactory;
import org.springframework.data.redis.core.RedisTemplate;
import org.springframework.data.redis.serializer.StringRedisSerializer;
import org.springframework.stereotype.Component;

import jakarta.annotation.PostConstruct;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.Collectors;

@Slf4j
@Component
@RequiredArgsConstructor
@ConditionalOnClass(RedisConnectionFactory.class)
public class RedisEntityVectorStore implements EntityVectorStoreService {

    private final EmbeddingModelFactory embeddingModelFactory;
    private final RedisConnectionFactory redisConnectionFactory;
    private final RedissonClient redissonClient;

    private RedisTemplate&lt;String, String&gt; redisTemplate;
    private final Map&lt;String, Boolean&gt; indexCreatedCache = new ConcurrentHashMap&lt;&gt;();
    
    @Value("${ai.embedding.model:text-embedding-v4}")
    private String embeddingModelName;
    
    @Value("${ai.redis.vector.index.prefix:lims}")
    private String indexPrefix;
    
    @Value("${ai.redis.vector.hnsw.m:16}")
    private int hnswM;
    
    @Value("${ai.redis.vector.hnsw.efConstruction:200}")
    private int hnswEfConstruction;

    @PostConstruct
    public void init() {
        this.redisTemplate = new RedisTemplate&lt;&gt;();
        this.redisTemplate.setConnectionFactory(redisConnectionFactory);
        this.redisTemplate.setKeySerializer(new StringRedisSerializer());
        this.redisTemplate.setValueSerializer(new StringRedisSerializer());
        this.redisTemplate.setHashKeySerializer(new StringRedisSerializer());
        this.redisTemplate.setHashValueSerializer(new StringRedisSerializer());
        this.redisTemplate.afterPropertiesSet();
    }

    @Override
    public String getVectorStoreType() {
        return "redis";
    }

    private String getIndexName(String entityType, String orgCode) {
        return indexPrefix + "_" + entityType + "_" + orgCode;
    }

    private String getKey(String indexName, String entityId) {
        return indexName + ":" + entityId;
    }

    private void createIndexIfNotExists(String indexName, int dim) {
        if (indexCreatedCache.containsKey(indexName)) return;

        synchronized (this) {
            if (indexCreatedCache.containsKey(indexName)) return;
            
            try {
                RSearch search = redissonClient.getSearch();
                List&lt;String&gt; indexes = search.getIndexes();
                if (!indexes.contains(indexName)) {
                    search.createIndex(indexName,
                        IndexOptions.defaults()
                            .on(IndexType.HASH)
                            .prefix(indexName + ":"),
                        FieldIndex.tag("entityId"),
                        FieldIndex.tag("orgCode"),
                        FieldIndex.tag("entityType"),
                        FieldIndex.text("content"),
                        FieldIndex.hnswVector("vector")
                            .type(VectorTypeParam.Type.FLOAT32)
                            .dim(dim)
                            .distance(VectorDistParam.DistanceMetric.COSINE)
                            .m(hnswM)
                            .efConstruction(hnswEfConstruction)
                    );
                    log.info("Redis vector index created: {}", indexName);
                }
                indexCreatedCache.put(indexName, true);
            } catch (Exception e) {
                log.debug("Index may already exist: {} ({})", indexName, e.getMessage());
                indexCreatedCache.put(indexName, true);
            }
        }
    }

    @Override
    public void storeVector(String entityType, String orgCode,
                            String entityId, String text) {
        storeBatch(entityType, orgCode, List.of(
            EntityVectorData.builder().entityId(entityId).text(text).build()));
    }

    @Override
    public void storeBatch(String entityType, String orgCode,
                           List&lt;EntityVectorData&gt; dataList) {
        if (dataList == null || dataList.isEmpty()) return;

        String indexName = getIndexName(entityType, orgCode);

        try {
            BaseEmbedModelService embedModelService =
                embeddingModelFactory.createModel(embeddingModelName);

            List&lt;String&gt; texts = dataList.stream()
                .map(EntityVectorData::getText).collect(Collectors.toList());
            List&lt;float[]&gt; vectors = embedModelService.embed(texts);

            createIndexIfNotExists(indexName, vectors.get(0).length);

            RBatch batch = redissonClient.createBatch();
            
            for (int i = 0; i &lt; dataList.size(); i++) {
                EntityVectorData data = dataList.get(i);
                String key = getKey(indexName, data.getEntityId());
                float[] vector = vectors.get(i);

                Map&lt;String, Object&gt; meta = new HashMap&lt;&gt;();
                meta.put("entityId", data.getEntityId());
                meta.put("content", data.getText());
                meta.put("orgCode", orgCode);
                meta.put("entityType", entityType);
                batch.getMap(key).putAllAsync(meta);

                byte[] vectorBytes = floatArrayToBytes(vector);
                batch.getMap(key, ByteArrayCodec.INSTANCE).putAsync("vector", vectorBytes);
            }

            batch.execute();

            log.info("Stored {} vectors for {}_{}, dim={}",
                dataList.size(), entityType, orgCode, vectors.get(0).length);
        } catch (Exception e) {
            log.error("Failed to store vectors", e);
            throw new RuntimeException("Failed to store vectors", e);
        }
    }

    @Override
    public List&lt;VectorSearchResult&gt; search(String entityType, String orgCode,
                                           String query, int topK) {
        return searchWithFilter(entityType, orgCode, query, topK, "*");
    }

    public List&lt;VectorSearchResult&gt; searchWithFilter(String entityType, String orgCode,
                                                     String query, int topK,
                                                     String filterQuery) {
        String indexName = getIndexName(entityType, orgCode);
        List&lt;VectorSearchResult&gt; results = new ArrayList&lt;&gt;();

        try {
            BaseEmbedModelService embedModelService =
                embeddingModelFactory.createModel(embeddingModelName);
            float[] queryVector = embedModelService.embed(List.of(query)).get(0);
            byte[] queryBytes = floatArrayToBytes(queryVector);

            RSearch search = redissonClient.getSearch();
            String knnQuery = String.format("(%s)=&gt;[KNN %d @vector $vec AS score]",
                filterQuery, topK);

            SearchResult sr = search.search(indexName, knnQuery,
                QueryOptions.defaults()
                    .params(Map.of("vec", queryBytes))
                    .returnAttributes(
                        new ReturnAttribute("entityId"),
                        new ReturnAttribute("content"),
                        new ReturnAttribute("score")
                    )
                    .dialect(2)
            );

            for (Document doc : sr.getDocuments()) {
                results.add(buildSearchResult(doc));
            }

            log.info("KNN search: index={}, filter={}, results={}/topK={}",
                indexName, filterQuery, results.size(), topK);
        } catch (Exception e) {
            log.error("Failed to search with filter (KNN)", e);
        }
        return results;
    }

    @Override
    public void delete(String entityType, String orgCode, String entityId) {
        String key = getKey(getIndexName(entityType, orgCode), entityId);
        try {
            redissonClient.getKeys().delete(key);
            log.debug("Deleted vector: {}", key);
        } catch (Exception e) {
            log.error("Failed to delete vector: {}", key, e);
        }
    }

    @Override
    public void deleteByOrg(String entityType, String orgCode) {
        String pattern = getIndexName(entityType, orgCode) + ":*";
        try {
            long deleted = redissonClient.getKeys().deleteByPattern(pattern);
            log.info("Deleted {} keys for {}_{}", deleted, entityType, orgCode);
        } catch (Exception e) {
            log.error("Failed to delete by org", e);
        }
    }

    private VectorSearchResult buildSearchResult(Document doc) {
        return VectorSearchResult.builder()
            .entityId(getAttr(doc, "entityId"))
            .text(getAttr(doc, "content"))
            .score(parseFloatAttr(doc, "score"))
            .build();
    }

    private String getAttr(Document doc, String key) {
        try {
            Object val = doc.getAttributes().get(key);
            return val != null ? val.toString() : "";
        } catch (NoSuchMethodError e) {
            if (doc instanceof Map) {
                Object val = ((Map&lt;?, ?&gt;) doc).get(key);
                return val != null ? val.toString() : "";
            }
            return "";
        }
    }

    private float parseFloatAttr(Document doc, String key) {
        String val = getAttr(doc, key);
        if (val == null || val.isEmpty()) return 0f;
        try {
            return Float.parseFloat(val);
        } catch (NumberFormatException e) {
            return 0f;
        }
    }

    private byte[] floatArrayToBytes(float[] arr) {
        ByteBuffer bb = ByteBuffer.allocate(arr.length * 4)
            .order(ByteOrder.LITTLE_ENDIAN);
        for (float v : arr) bb.putFloat(v);
        return bb.array();
    }
}

