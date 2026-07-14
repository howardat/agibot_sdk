import com.agibot.aiem.sdk.AgentAuthCallback;
import com.agibot.aiem.sdk.AgentParam;
import com.agibot.aiem.sdk.AgentSdk;
import com.agibot.aiem.sdk.passive.Asr2LlmCallback;
import com.agibot.aiem.sdk.passive.Asr2LlmResponse;

/**
 * Asr2Llm example — assembled per the official SOP:
 * "通用骨架" (common skeleton) + the Asr2Llm {@code onRequest} body.
 * Step 3 of the SOP: modify appId / appKey / appSecret to your own.
 */
public class Asr2LlmDemo {

    public static void main(String[] args) {
        String url = "wss://open.agibot.com/api/V1/open-portal/app/wss/agent-sdk";

        // Step 3: modify these to your own credentials from the Lingxin open platform.
        // Read from environment variables so secrets are not committed to source; replace
        // with literal strings (as shown in the SOP) if you prefer.
        String appId = System.getenv("AGIBOT_APPID");
        String appKey = System.getenv("AGIBOT_APPKEY");
        String appSecret = System.getenv("AGIBOT_API");

        AgentSdk agentSdk = AgentSdk.create(url, appId, appKey, appSecret);

        agentSdk.registerAuth(new AgentAuthCallback() {
            @Override
            public void onAuthState(String appId, int code, String msg) {
            }
        });

        agentSdk.registerAsr2Llm(new Asr2LlmCallback(agentSdk) {
            /**
             * @param text 查询文本，一般为 final asr
             */
            @Override
            public void onRequest(String agentId, String eventId, String text,
                                  AgentParam param, Asr2LlmResponse response) {
                // 拿 text 做语义理解 + LLM
                response.onInterrupt(eventId, "chat", null);

                String itemId = "itemId_000001";
                AgentParam skillParam = AgentParam.create().setInteger("step", 3);
                response.onSkill(eventId, itemId, "movement", "move_forward", skillParam);

                String textDelta = "假设这就是LLM流式生成的结果";
                response.onLlmItemDelta(eventId, itemId, textDelta);
                response.onLlmItemDone(eventId, itemId);
                response.onLlmDone(eventId);

                // response.onError(eventId, 1010, "...");
            }
            // ... 基类共享回调 ...
        });

        agentSdk.initialize();
    }
}
