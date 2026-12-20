import { createRoot } from 'react-dom/client'
import { ChatMessage } from '@/components/ui/chat-message'
import { ChatMarkdown } from '@/components/ui/chat-markdown'
import '../../src/index.css'

createRoot(document.getElementById('root')!).render(
  <div className="mx-auto max-w-2xl p-4">
    <ChatMessage role="assistant">
      <ChatMarkdown>
        {String.raw`短い式 $x^2 + y^2 = z^2$ は文章の途中にあります。

長い式 $\displaystyle \frac{a_1+a_2+a_3+a_4+a_5+a_6+a_7+a_8+a_9+a_{10}+a_{11}+a_{12}}{\sqrt{1+\frac{x_1^2+x_2^2}{1+y_1^2+y_2^2}}}$ の続きです。

背の高い式 $\displaystyle \sum_{i=1}^{n} \frac{\sqrt{\frac{x_i^2+1}{y_i^2+1}}}{1+\frac{1}{1+x_i}}$ も読めます。

ブロック数式:

$$
\displaystyle \frac{a_1+a_2+a_3+a_4+a_5+a_6+a_7+a_8+a_9+a_{10}+a_{11}+a_{12}}{1+x^2}
$$

添字で終わる式 $a_1$ と、演算子で折り返せる式 $Q(s, a) = r(s, a) + \gamma \max_{a'} Q(s', a') + \alpha \sum_{s'} P(s' \mid s, a) V(s')$ は文の途中に書けます。`}
      </ChatMarkdown>
    </ChatMessage>
  </div>
)
